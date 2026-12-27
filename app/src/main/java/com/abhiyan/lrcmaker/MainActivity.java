package com.abhiyan.lrcmaker;

import android.app.Activity;
import android.app.ActivityManager;
import android.os.Build;
import android.os.Debug;
import android.os.SystemClock;
import android.view.WindowManager;
import android.app.DownloadManager;
import android.media.MediaMetadataRetriever;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.webkit.*;
import android.widget.Toast;
import org.json.JSONObject;
import java.io.File;
import java.util.HashMap;
import java.util.Map;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

public class MainActivity extends Activity {
    private static final int PICK = 1, SAVE = 2;
    private static final String BASE_MODEL = "ggml-base.bin";
    private static final String BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin";
    private static final String TURBO_MODEL = "ggml-large-v3-turbo-q5_0.bin";
    private static final String TURBO_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin";
    private WebView web;
    private ValueCallback<Uri[]> chooser;
    private String pending;
    private Uri selectedAudio;
    private volatile String info = "{}";
    private DownloadManager dm;
    private long downloadId = -1;
    private String activeModel = "base";
    private volatile boolean transcribing;
    private final Map<String, Long> downloadIds = new HashMap<>();
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable downloadProgressTask = new Runnable() {
        @Override public void run() {
            if (downloadId > 0 && "downloading".equals(modelStatus(activeModel))) {
                sendJs("window.onModelProgress && window.onModelProgress(" + downloadProgressJson(activeModel) + ")");
                handler.postDelayed(this, 500);
            }
        }
    };

    private final BroadcastReceiver downloadReceiver = new BroadcastReceiver() {
        @Override public void onReceive(Context c, Intent i) {
            long completedId = i.getLongExtra(DownloadManager.EXTRA_DOWNLOAD_ID, -1);
            String key = null;
            for (Map.Entry<String, Long> entry : downloadIds.entrySet()) if (entry.getValue() == completedId) key = entry.getKey();
            if (key != null) {
                final String completedModel = key;
                runOnUiThread(() -> {
                    String status = modelStatus(completedModel);
                    sendJs("window.onModelStatus && window.onModelStatus(" + JSONObject.quote(completedModel) + "," + JSONObject.quote("ready".equals(status) ? "success" : "failed") + ")");
                    handler.removeCallbacks(downloadProgressTask);
                });
            }
        }
    };

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        dm = (DownloadManager)getSystemService(DOWNLOAD_SERVICE);
        web = new WebView(this);
        setContentView(web);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        web.addJavascriptInterface(new Bridge(), "Android");
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams p) {
                if (chooser != null) chooser.onReceiveValue(null);
                chooser = cb;
                selectedAudio = null;
                Intent i = new Intent(Intent.ACTION_GET_CONTENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("audio/*");
                startActivityForResult(i, PICK);
                return true;
            }
        });
        web.loadUrl("file:///android_asset/index.html");
        IntentFilter filter = new IntentFilter(DownloadManager.ACTION_DOWNLOAD_COMPLETE);
        if (android.os.Build.VERSION.SDK_INT >= 33) registerReceiver(downloadReceiver, filter, Context.RECEIVER_NOT_EXPORTED);
        else registerReceiver(downloadReceiver, filter);
    }

    private String modelName(String key) { return "turbo".equals(key) ? TURBO_MODEL : BASE_MODEL; }
    private String modelUrl(String key) { return "turbo".equals(key) ? TURBO_URL : BASE_URL; }
    private boolean modelFileValid(String key) { File f = modelFile(key); if (!f.exists() || !f.isFile() || !f.canRead()) return false; return "turbo".equals(key) ? f.length() == 574_041_195L : f.length() > 10_000_000L; }
    private File modelFile(String key) { return new File(getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS), modelName(key)); }

    private String modelStatus(String key) {
        Long id = downloadIds.get(key);
        if (id != null && id > 0) {
            DownloadManager.Query q = new DownloadManager.Query().setFilterById(id);
            try (Cursor c = dm.query(q)) {
                if (c != null && c.moveToFirst()) {
                    int status = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS));
                    if (status == DownloadManager.STATUS_RUNNING || status == DownloadManager.STATUS_PENDING || status == DownloadManager.STATUS_PAUSED) return "downloading";
                    if (status == DownloadManager.STATUS_FAILED) return "failed";
                    if (status == DownloadManager.STATUS_SUCCESSFUL) {
                        return modelFileValid(key) ? "ready" : "failed";
                    }
                }
            }
        }
        // After an app update/restart, the completed model is reused from the same app-private path.
        return modelFileValid(key) ? "ready" : "missing";
    }

    private String downloadProgressJson(String key) {
        JSONObject o = new JSONObject();
        Long id = downloadIds.get(key);
        if (id == null || id <= 0) return "{\"percent\":0,\"downloaded\":0,\"total\":0}";
        DownloadManager.Query q = new DownloadManager.Query().setFilterById(id);
        try (Cursor c = dm.query(q)) {
            if (c != null && c.moveToFirst()) {
                long got = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR));
                long total = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES));
                o.put("downloaded", Math.max(0, got));
                o.put("total", Math.max(0, total));
                o.put("percent", total > 0 ? Math.min(100, got * 100 / total) : 0);
            }
        } catch (Exception ignored) {}
        return o.toString();
    }

    private void readInfo(Uri uri) {
        JSONObject o = new JSONObject();
        MediaMetadataRetriever m = new MediaMetadataRetriever();
        try {
            m.setDataSource(this, uri);
            o.put("title", m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_TITLE));
            o.put("artist", m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_ARTIST));
            o.put("album", m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_ALBUM));
        } catch (Exception ignored) {
        } finally { try { m.release(); } catch (Exception ignored) {} }
        info = o.toString();
    }

    private void sendJs(String js) {
        if (web != null) web.post(() -> web.evaluateJavascript(js, null));
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        Uri uri = res == RESULT_OK && data != null ? data.getData() : null;
        if (req == PICK && chooser != null) {
            selectedAudio = uri;
            if (uri != null) readInfo(uri); else info = "{}";
            chooser.onReceiveValue(uri == null ? null : new Uri[]{uri});
            chooser = null;
        } else if (req == SAVE && uri != null && pending != null) {
            try (OutputStream out = getContentResolver().openOutputStream(uri, "wt")) {
                out.write(pending.getBytes(StandardCharsets.UTF_8));
                Toast.makeText(this, "File tersimpan", Toast.LENGTH_SHORT).show();
            } catch (Exception e) {
                Toast.makeText(this, "Gagal menyimpan: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        }
        super.onActivityResult(req, res, data);
    }

    private String appVersion() {
        try { return getPackageManager().getPackageInfo(getPackageName(), 0).versionName; }
        catch (Exception e) { return "?"; }
    }

    // CPU time that keeps rising means the engine is computing; a flat value means it is stalled.
    private void startHeartbeat(Thread worker) {
        final long started = SystemClock.elapsedRealtime();
        final long cpuStart = android.os.Process.getElapsedCpuTime();
        handler.postDelayed(new Runnable() {
            @Override public void run() {
                if (!worker.isAlive()) return;
                ActivityManager.MemoryInfo mem = new ActivityManager.MemoryInfo();
                ((ActivityManager) getSystemService(ACTIVITY_SERVICE)).getMemoryInfo(mem);
                DiagLog.add(MainActivity.this, "detak: " + (SystemClock.elapsedRealtime() - started) / 1000 + " dtk, cpu "
                        + (android.os.Process.getElapsedCpuTime() - cpuStart) / 1000 + " dtk, heap native "
                        + Debug.getNativeHeapAllocatedSize() / 1048576 + " MB, RAM bebas " + mem.availMem / 1048576
                        + " MB, lowMemory=" + mem.lowMemory);
                handler.postDelayed(this, 10000);
            }
        }, 10000);
    }

    public class Bridge {
        @JavascriptInterface public String getModelStatus(String key) { return modelStatus(key); }
        @JavascriptInterface public String getInfo() { return info; }
        @JavascriptInterface public String getDownloadProgress(String key) { return downloadProgressJson(key); }

        @JavascriptInterface public void downloadModel(String key) {
            runOnUiThread(() -> {
                if ("ready".equals(modelStatus(key))) {
                    sendJs("window.onModelStatus && window.onModelStatus(" + JSONObject.quote(key) + ",'ready')");
                    return;
                }
                try {
                    // Delete only an invalid/incomplete copy of this model; keep the other model untouched.
                    if (!modelFileValid(key)) { File invalid = modelFile(key); if (invalid.exists()) invalid.delete(); }
                    DownloadManager.Request r = new DownloadManager.Request(Uri.parse(modelUrl(key)));
                    r.setTitle("LRC Maker - Model AI " + ("turbo".equals(key) ? "Large-v3 Turbo" : "Base"));
                    r.setDescription("Mengunduh model Whisper multilingual (" + ("turbo".equals(key) ? "574 MB" : "148 MB") + ")");
                    r.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
                    r.setAllowedOverMetered(true);
                    r.setAllowedOverRoaming(false);
                    r.setDestinationInExternalFilesDir(MainActivity.this, Environment.DIRECTORY_DOWNLOADS, modelName(key));
                    downloadId = dm.enqueue(r);
                    activeModel = key;
                    downloadIds.put(key, downloadId);
                    sendJs("window.onModelStatus && window.onModelStatus(" + JSONObject.quote(key) + ",'downloading')");
                    handler.removeCallbacks(downloadProgressTask);
                    handler.post(downloadProgressTask);
                } catch (Exception e) {
                    sendJs("window.onModelStatus && window.onModelStatus(" + JSONObject.quote(key) + ",'failed')");
                }
            });
        }

        @JavascriptInterface public void startOfflineTranscription(String modelKey, String mode, String language) {
            final Uri audio = selectedAudio;
            if (audio == null) {
                sendJs("window.onOfflineResult && window.onOfflineResult({error:'Pilih file audio terlebih dahulu'})");
                return;
            }
            if (!"ready".equals(modelStatus(modelKey))) {
                sendJs("window.onOfflineResult && window.onOfflineResult({error:'Unduh model AI terlebih dahulu'})");
                return;
            }
            if (transcribing) return;
            transcribing = true;
            runOnUiThread(() -> getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON));
            DiagLog.trim(MainActivity.this);
            DiagLog.add(MainActivity.this, "=== mulai: app " + appVersion() + ", " + Build.MANUFACTURER + " " + Build.MODEL
                    + ", Android " + Build.VERSION.RELEASE + ", abi " + Build.SUPPORTED_ABIS[0]
                    + ", model " + modelKey + " (" + modelFile(modelKey).length() + " byte), mode " + mode + ", bahasa " + language);
            final Thread worker = new Thread(() -> {
                try {
                    String result = OfflineWhisper.transcribe(MainActivity.this, audio, modelFile(modelKey).getAbsolutePath(), language, mode,
                        (percent, stage) -> sendJs("window.onOfflineProgress && window.onOfflineProgress(" + percent + "," + JSONObject.quote(stage) + ")"));
                    JSONObject data = new JSONObject(result);
                    data.put("mode", mode);
                    DiagLog.add(MainActivity.this, data.has("error") ? "hasil: error " + data.optString("error") : "hasil: sukses");
                    sendJs("window.onOfflineResult && window.onOfflineResult(" + data.toString() + ")");
                } catch (Throwable e) {
                    DiagLog.add(MainActivity.this, "exception: " + android.util.Log.getStackTraceString(e));
                    JSONObject err = new JSONObject();
                    try { err.put("error", e.getMessage() == null ? "Gagal memproses audio" : e.getMessage()); } catch (Exception ignored) {}
                    sendJs("window.onOfflineResult && window.onOfflineResult(" + err.toString() + ")");
                } finally {
                    transcribing = false;
                    runOnUiThread(() -> getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON));
                }
            }, "offline-whisper");
            worker.start();
            startHeartbeat(worker);
        }

        @JavascriptInterface public void exportLog() {
            save("lrcmaker-diagnostik.txt", DiagLog.read(MainActivity.this));
        }

        @JavascriptInterface public void save(String name, String text) {
            runOnUiThread(() -> {
                pending = text;
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("application/octet-stream");
                i.putExtra(Intent.EXTRA_TITLE, name);
                startActivityForResult(i, SAVE);
            });
        }
    }

    @Override protected void onPause() { super.onPause(); if (web != null) web.onPause(); }
    @Override protected void onResume() { super.onResume(); if (web != null) web.onResume(); }
    @Override protected void onDestroy() {
        handler.removeCallbacks(downloadProgressTask);
        try { unregisterReceiver(downloadReceiver); } catch (Exception ignored) {}
        if (web != null) web.destroy();
        super.onDestroy();
    }
}
