package com.abhiyan.lrcmaker;

import android.content.Context;
import android.util.Log;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** Diagnostic log kept in app-private storage. It never contains transcript text. */
final class DiagLog {
    private static final int MAX_BYTES = 256 * 1024;
    private DiagLog() {}

    static File file(Context c) { return new File(c.getFilesDir(), "diagnostik.log"); }

    static synchronized void add(Context c, String message) {
        String line = new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date()) + " java: " + message + "\n";
        try (FileOutputStream out = new FileOutputStream(file(c), true)) {
            out.write(line.getBytes(StandardCharsets.UTF_8));
        } catch (Exception e) {
            Log.w("LRCWhisper", "log gagal ditulis", e);
        }
    }

    /** Keeps only the newest part so the file cannot grow without limit. */
    static synchronized void trim(Context c) {
        File f = file(c);
        if (f.length() <= MAX_BYTES) return;
        try {
            byte[] tail = new byte[MAX_BYTES / 2];
            try (RandomAccessFile in = new RandomAccessFile(f, "r")) {
                in.seek(f.length() - tail.length);
                in.readFully(tail);
            }
            try (FileOutputStream out = new FileOutputStream(f)) { out.write(tail); }
        } catch (Exception e) {
            Log.w("LRCWhisper", "log gagal dipangkas", e);
        }
    }

    static synchronized String read(Context c) {
        File f = file(c);
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] data = new byte[(int) f.length()];
            int off = 0, n;
            while (off < data.length && (n = in.read(data, off, data.length - off)) > 0) off += n;
            return new String(data, 0, off, StandardCharsets.UTF_8);
        } catch (Exception e) {
            return "Log belum ada.\n";
        }
    }
}
