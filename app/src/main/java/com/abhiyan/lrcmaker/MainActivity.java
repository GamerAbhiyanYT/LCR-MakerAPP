package com.abhiyan.lrcmaker;

import android.app.Activity;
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
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

public class MainActivity extends Activity {
    private static final int PICK = 1, SAVE = 2;
    private static final String MODEL = "ggml-base.bin";
    private static final String MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin";
    private WebView web;
    private ValueCallback<Uri[]> chooser;
    private String pending;
    private Uri selectedAudio;
    private volatile String info = "{}";
    private DownloadManager dm;
    private long downloadId = -1;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable downloadProgressTask = new Runnable() {
        @Override public void run() {
            if (downloadId > 0 && "downloading".equals(modelStatus())) {
                sendJs("window.onModelProgress && window.onModelProgress(" + downloadProgressJson() + ")");
                handler.postDelayed(this, 500);
            }
        }
    };

    private final BroadcastReceiver downloadReceiver = new BroadcastReceiver() {
        @Override public void onReceive(Context c, Intent i) {
            if (i.getLongExtra(DownloadManager.EXTRA_DOWNLOAD_ID, -1) == downloadId) {
                runOnUiThread(() -> {
                    String status = modelStatus();
                    if ("ready".equals(status)) sendJs("window.onModelStatus && window.onModelStatus('success')");
                    else sendJs("window.onModelStatus && window.onModelStatus('failed')");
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

    private File modelFile() { return new File(getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS), MODEL); }

    private String modelStatus() {
        if (downloadId > 0) {
            DownloadManager.Query q = new DownloadManager.Query().setFilterById(downloadId);
            try (Cursor c = dm.query(q)) {
                if (c != null && c.moveToFirst()) {
                    int status = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS));
                    if (status == DownloadManager.STATUS_RUNNING || status == DownloadManager.STATUS_PENDING || status == DownloadManager.STATUS_PAUSED) return "downloading";
                    if (status == DownloadManager.STATUS_FAILED) return "failed";
                    if (status == DownloadManager.STATUS_SUCCESSFUL) {
                        return modelFile().exists() && modelFile().length() > 10_000_000 ? "ready" : "failed";
                    }
                }
            }
        }
        // After an app update/restart, the completed model is reused from the same app-private path.
        return modelFile().exists() && modelFile().length() > 10_000_000 ? "ready" : "missing";
    }

    private String downloadProgressJson() {
        JSONObject o = new JSONObject();
        if (downloadId <= 0) return "{\"percent\":0,\"downloaded\":0,\"total\":0}";
        DownloadManager.Query q = new DownloadManager.Query().setFilterById(downloadId);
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
                Toast.makeText(this, "File .lrc tersimpan", Toast.LENGTH_SHORT).show();
            } catch (Exception e) {
                Toast.makeText(this, "Gagal menyimpan: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        }
        super.onActivityResult(req, res, data);
    }

    public class Bridge {
        @JavascriptInterface public String getModelStatus() { return modelStatus(); }
        @JavascriptInterface public String getInfo() { return info; }
        @JavascriptInterface public String getDownloadProgress() { return downloadProgressJson(); }

        @JavascriptInterface public void downloadModel() {
            runOnUiThread(() -> {
                if ("ready".equals(modelStatus())) {
                    sendJs("window.onModelStatus && window.onModelStatus('ready')");
                    return;
                }
                try {
                    DownloadManager.Request r = new DownloadManager.Request(Uri.parse(MODEL_URL));
                    r.setTitle("LRC Maker - Model AI");
                    r.setDescription("Mengunduh model Whisper multilingual (sekitar 148 MB)");
                    r.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
                    r.setAllowedOverMetered(true);
                    r.setAllowedOverRoaming(false);
                    r.setDestinationInExternalFilesDir(MainActivity.this, Environment.DIRECTORY_DOWNLOADS, MODEL);
                    downloadId = dm.enqueue(r);
                    sendJs("window.onModelStatus && window.onModelStatus('downloading')");
                    handler.removeCallbacks(downloadProgressTask);
                    handler.post(downloadProgressTask);
                } catch (Exception e) {
                    sendJs("window.onModelStatus && window.onModelStatus('failed')");
                }
            });
        }

        @JavascriptInterface public void startOfflineTranscription(String mode, String language) {
            final Uri audio = selectedAudio;
            if (audio == null) {
                sendJs("window.onOfflineResult && window.onOfflineResult({error:'Pilih file audio terlebih dahulu'})");
                return;
            }
            if (!"ready".equals(modelStatus())) {
                sendJs("window.onOfflineResult && window.onOfflineResult({error:'Unduh model AI terlebih dahulu'})");
                return;
            }
            new Thread(() -> {
                try {
                    String result = OfflineWhisper.transcribe(MainActivity.this, audio, modelFile().getAbsolutePath(), language, mode,
                        (percent, stage) -> sendJs("window.onOfflineProgress && window.onOfflineProgress(" + percent + "," + JSONObject.quote(stage) + ")"));
                    JSONObject data = new JSONObject(result);
                    data.put("mode", mode);
                    sendJs("window.onOfflineResult && window.onOfflineResult(" + data.toString() + ")");
                } catch (Throwable e) {
                    JSONObject err = new JSONObject();
                    try { err.put("error", e.getMessage() == null ? "Gagal memproses audio" : e.getMessage()); } catch (Exception ignored) {}
                    sendJs("window.onOfflineResult && window.onOfflineResult(" + err.toString() + ")");
                }
            }, "offline-whisper").start();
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
