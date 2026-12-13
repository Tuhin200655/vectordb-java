package com.vectordb;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Lightweight zero-dependency JSON serialization and parsing helpers.
 */
public final class JsonUtil {
    private JsonUtil() {}

    public static String quote(String s) {
        if (s == null) {
            return "\"\"";
        }
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
        return sb.toString();
    }

    public static String formatVec(float[] v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(String.format(Locale.ROOT, "%.4f", v[i]));
        }
        sb.append(']');
        return sb.toString();
    }

    public static float[] parseVec(String s) {
        if (s == null || s.isBlank()) {
            return new float[0];
        }
        String[] parts = s.split(",");
        List<Float> list = new ArrayList<>(parts.length);
        for (String part : parts) {
            String trimmed = part.trim();
            if (!trimmed.isEmpty()) {
                try {
                    list.add(Float.parseFloat(trimmed));
                } catch (NumberFormatException ignored) {
                }
            }
        }
        float[] res = new float[list.size()];
        for (int i = 0; i < list.size(); i++) {
            res[i] = list.get(i);
        }
        return res;
    }

    public static String extractString(String body, String key) {
        if (body == null) {
            return "";
        }
        int p = body.indexOf("\"" + key + "\"");
        if (p < 0) {
            return "";
        }
        int colon = body.indexOf(':', p + key.length() + 2);
        if (colon < 0) {
            return "";
        }
        int idx = colon + 1;
        while (idx < body.length() && Character.isWhitespace(body.charAt(idx))) {
            idx++;
        }
        if (idx >= body.length() || body.charAt(idx) != '"') {
            return "";
        }
        idx++;
        StringBuilder sb = new StringBuilder();
        while (idx < body.length()) {
            char c = body.charAt(idx);
            if (c == '"') {
                break;
            }
            if (c == '\\' && idx + 1 < body.length()) {
                idx++;
                char esc = body.charAt(idx);
                switch (esc) {
                    case '"' -> sb.append('"');
                    case '\\' -> sb.append('\\');
                    case '/' -> sb.append('/');
                    case 'n' -> sb.append('\n');
                    case 'r' -> sb.append('\r');
                    case 't' -> sb.append('\t');
                    case 'b' -> sb.append('\b');
                    case 'f' -> sb.append('\f');
                    case 'u' -> {
                        if (idx + 4 < body.length()) {
                            String hex = body.substring(idx + 1, idx + 5);
                            try {
                                sb.append((char) Integer.parseInt(hex, 16));
                                idx += 4;
                            } catch (NumberFormatException e) {
                                sb.append('u');
                            }
                        } else {
                            sb.append('u');
                        }
                    }
                    default -> sb.append(esc);
                }
            } else {
                sb.append(c);
            }
            idx++;
        }
        return sb.toString();
    }

    public static int extractInt(String body, String key, int defaultValue) {
        if (body == null) {
            return defaultValue;
        }
        int p = body.indexOf("\"" + key + "\"");
        if (p < 0) {
            return defaultValue;
        }
        int colon = body.indexOf(':', p + key.length() + 2);
        if (colon < 0) {
            return defaultValue;
        }
        int idx = colon + 1;
        while (idx < body.length() && Character.isWhitespace(body.charAt(idx))) {
            idx++;
        }
        int start = idx;
        if (idx < body.length() && body.charAt(idx) == '-') {
            idx++;
        }
        while (idx < body.length() && Character.isDigit(body.charAt(idx))) {
            idx++;
        }
        if (idx == start || (idx == start + 1 && body.charAt(start) == '-')) {
            return defaultValue;
        }
        try {
            return Integer.parseInt(body.substring(start, idx));
        } catch (NumberFormatException e) {
            return defaultValue;
        }
    }

    public static float[] extractFloatArray(String body, String key) {
        if (body == null) {
            return new float[0];
        }
        int p = body.indexOf("\"" + key + "\"");
        if (p < 0) {
            return new float[0];
        }
        int open = body.indexOf('[', p);
        if (open < 0) {
            return new float[0];
        }
        int close = open + 1;
        int depth = 1;
        while (close < body.length() && depth > 0) {
            char c = body.charAt(close);
            if (c == '[') {
                depth++;
            } else if (c == ']') {
                depth--;
            }
            close++;
        }
        if (depth != 0) {
            return new float[0];
        }
        return parseVec(body.substring(open + 1, close - 1));
    }
}
