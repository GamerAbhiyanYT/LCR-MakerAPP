package com.abhiyan.lrcmaker;

import android.content.Context;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public final class OfflineWhisper {
    static { System.loadLibrary("lrc_whisper"); }
    private OfflineWhisper() {}

    public interface ProgressListener {
        void onProgress(int percent, String stage);
        /** One recognised line as UTF-8 JSON, sent while transcription is still running. */
        void onLine(byte[] json);
    }

    private static volatile boolean cancelled;

    /** Instruction sets the processor reports; decides which engine variant can be used. */
    private static String cpuFeatures() {
        try (java.io.BufferedReader in = new java.io.BufferedReader(new java.io.FileReader("/proc/cpuinfo"))) {
            String line;
            while ((line = in.readLine()) != null) if (line.startsWith("Features")) return line;
        } catch (Exception ignored) {}
        return "tidak diketahui";
    }
    private static native void setCancelNative(boolean cancel);
    private static native void setLoadNative(int threads, int nice);

    /** 0 = light, 1 = balanced, 2 = full speed. */
    static void setLoad(int level) {
        if (level <= 0) setLoadNative(2, 10);
        else if (level == 1) setLoadNative(4, 5);
        else setLoadNative(6, 0);
    }

    /** Call with false before starting, true to stop the running transcription. */
    static void setCancelled(boolean cancel) {
        cancelled = cancel;
        setCancelNative(cancel);
    }

    private static native byte[] transcribeNative(String modelPath, float[] audio, String language, String mode, ProgressListener listener, String logPath,
                                                  String libDir, boolean preciseTime,
                                                  String detectorPath);

    public static float[] decodeTo16kMono(Context context, Uri uri, ProgressListener listener) throws Exception {
        MediaExtractor extractor = new MediaExtractor();
        extractor.setDataSource(context, uri, null);
        int track = -1;
        MediaFormat format = null;
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            MediaFormat f = extractor.getTrackFormat(i);
            String mime = f.getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith("audio/")) { track = i; format = f; break; }
        }
        if (track < 0 || format == null) throw new IllegalArgumentException("File tidak memiliki track audio");
        extractor.selectTrack(track);
        String mime = format.getString(MediaFormat.KEY_MIME);
        MediaCodec codec = MediaCodec.createDecoderByType(mime);
        ByteArrayOutputStream pcm = new ByteArrayOutputStream();
        int sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE);
        int channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
        DiagLog.add(context, "format input: " + format);
        codec.configure(format, null, null, 0);
        codec.start();
        boolean inputDone = false, outputDone = false;
        long totalBytes = -1;
        try { totalBytes = format.getLong(MediaFormat.KEY_DURATION) * sampleRate * channels * 2 / 1000000L; } catch (Exception ignored) {}
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        try {
            while (!outputDone) {
                if (cancelled) throw new IllegalStateException("Proses dibatalkan");
                if (!inputDone) {
                    int in = codec.dequeueInputBuffer(10000);
                    if (in >= 0) {
                        ByteBuffer b = codec.getInputBuffer(in);
                        int size = extractor.readSampleData(b, 0);
                        if (size < 0) {
                            codec.queueInputBuffer(in, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputDone = true;
                        } else {
                            codec.queueInputBuffer(in, 0, size, extractor.getSampleTime(), 0);
                            extractor.advance();
                            if (listener != null && totalBytes > 0) listener.onProgress((int)Math.min(15, (pcm.size() * 15L) / totalBytes), "Membaca audio");
                        }
                    }
                }
                int out = codec.dequeueOutputBuffer(info, 10000);
                if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) DiagLog.add(context, "format output: " + codec.getOutputFormat());
                if (out >= 0) {
                    ByteBuffer b = codec.getOutputBuffer(out);
                    if (b != null && info.size > 0) {
                        b.position(info.offset); b.limit(info.offset + info.size);
                        byte[] chunk = new byte[info.size]; b.get(chunk); pcm.write(chunk);
                    }
                    outputDone = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    codec.releaseOutputBuffer(out, false);
                }
            }
        } finally {
            try { codec.stop(); } catch (Exception ignored) {}
            codec.release(); extractor.release();
        }
        byte[] raw = pcm.toByteArray();
        int frameCount = raw.length / (2 * channels);
        if (frameCount == 0) throw new IllegalArgumentException("Audio tidak dapat didekode");
        float[] mono = new float[frameCount];
        ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < frameCount; i++) {
            float sum = 0;
            for (int c = 0; c < channels; c++) sum += bb.getShort() / 32768.0f;
            mono[i] = sum / channels;
        }
        int outCount = Math.max(1, (int)((long)frameCount * 16000 / sampleRate));
        float[] resampled = new float[outCount];
        for (int i = 0; i < outCount; i++) {
            double pos = (double)i * sampleRate / 16000;
            int left = Math.min(frameCount - 1, (int)pos);
            int right = Math.min(frameCount - 1, left + 1);
            float frac = (float)(pos - left);
            resampled[i] = mono[left] * (1 - frac) + mono[right] * frac;
        }
        if (listener != null) listener.onProgress(15, "Audio siap dianalisis");
        return resampled;
    }

    public static String transcribe(Context context, Uri uri, String modelPath, String language, String mode, boolean preciseTime,
                                    ProgressListener listener) throws Exception {
        DiagLog.add(context, "decode audio mulai");
        float[] samples = decodeTo16kMono(context, uri, listener);
        DiagLog.add(context, "decode audio selesai: " + samples.length + " sampel 16 kHz (" + samples.length / 16000 + " dtk)");
        // Mixed-language mode detects each chunk's language with the small Base model when it is installed.
        java.io.File base = new java.io.File(new java.io.File(modelPath).getParentFile(), "ggml-base.bin");
        DiagLog.add(context, "cpu: " + cpuFeatures());
        byte[] result = transcribeNative(modelPath, samples, language, mode, listener, DiagLog.file(context).getAbsolutePath(),
                context.getApplicationInfo().nativeLibraryDir, preciseTime,
                base.length() > 140_000_000L ? base.getAbsolutePath() : "");
        return new String(result, java.nio.charset.StandardCharsets.UTF_8);
    }
}
