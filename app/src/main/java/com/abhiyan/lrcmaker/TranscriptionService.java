package com.abhiyan.lrcmaker;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.os.PowerManager;

/** Holds the process in the foreground while Whisper works and shows its progress. */
public class TranscriptionService extends Service {
    private static final String CHANNEL = "transkripsi";
    private static final int ONGOING_ID = 1, DONE_ID = 2;
    private static volatile boolean running;
    private static volatile int percent;
    private static volatile long startedAt;
    private PowerManager.WakeLock wakeLock;

    static void reset(Context c) {
        percent = 0;
        startedAt = System.currentTimeMillis();
        c.getSystemService(NotificationManager.class).cancel(DONE_ID);
    }

    static synchronized void update(Context c, int value) {
        percent = value;
        if (running) c.getSystemService(NotificationManager.class).notify(ONGOING_ID, ongoing(c));
    }

    static void done(Context c, String message) {
        c.getSystemService(NotificationManager.class).notify(DONE_ID, builder(c)
                .setContentTitle("LRC Maker")
                .setContentText(message)
                .setAutoCancel(true)
                .build());
    }

    private static Notification.Builder builder(Context c) {
        Notification.Builder builder;
        if (Build.VERSION.SDK_INT >= 26) {
            c.getSystemService(NotificationManager.class).createNotificationChannel(
                    new NotificationChannel(CHANNEL, "Transkripsi", NotificationManager.IMPORTANCE_LOW));
            builder = new Notification.Builder(c, CHANNEL);
        } else {
            builder = new Notification.Builder(c);
        }
        return builder
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentIntent(PendingIntent.getActivity(c, 0,
                        new Intent(c, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
                        PendingIntent.FLAG_IMMUTABLE));
    }

    private static Notification ongoing(Context c) {
        // Asks Android 16+ to treat this as a Live Update (status bar chip / island where the phone supports it).
        Bundle live = new Bundle();
        live.putBoolean("android.requestPromotedOngoing", true);
        return builder(c)
                .setContentTitle("Membuat lirik " + percent + "%")
                .setContentText(percent < 15 ? "Menyiapkan audio" : "Mengenali suara")
                .setProgress(100, percent, false)
                .setWhen(startedAt)
                .setUsesChronometer(true)
                .setOnlyAlertOnce(true)
                .setOngoing(true)
                .addExtras(live)
                .build();
    }

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        synchronized (TranscriptionService.class) {
            if (Build.VERSION.SDK_INT >= 29) startForeground(ONGOING_ID, ongoing(this), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
            else startForeground(ONGOING_ID, ongoing(this));
            running = true;
        }
        if (wakeLock == null) {
            wakeLock = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "lrcmaker:whisper");
            wakeLock.acquire(2 * 60 * 60 * 1000L);
        }
        return START_NOT_STICKY;
    }

    @Override public void onDestroy() {
        synchronized (TranscriptionService.class) { running = false; }
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        super.onDestroy();
    }
}
