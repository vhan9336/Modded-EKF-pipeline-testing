package research.ekf;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

public final class EKFWeb {
    private static final EKFComparison COMPARISON = new EKFComparison();
    private static final Path HTML_PATH = Path.of("src", "ekf_web.html");

    private EKFWeb() {}

    public static void main(String[] args) throws IOException {
        int port = args.length == 0 ? 8765 : Integer.parseInt(args[0]);
        if (args.length > 1 || port < 1 || port > 65_535) {
            throw new IllegalArgumentException("Usage: EKFWeb [port 1-65535]");
        }
        HttpServer server = HttpServer.create(
            new InetSocketAddress("127.0.0.1", port),
            0
        );
        server.createContext("/", EKFWeb::handle);
        server.setExecutor(Executors.newCachedThreadPool());

        ScheduledExecutorService simulation = Executors.newSingleThreadScheduledExecutor(
            task -> {
                Thread thread = new Thread(task, "ekf-simulation");
                thread.setDaemon(true);
                return thread;
            }
        );
        simulation.scheduleAtFixedRate(() -> {
            try {
                COMPARISON.step();
            } catch (RuntimeException error) {
                System.err.println("EKF simulation stopped after an update failure.");
                error.printStackTrace(System.err);
                throw error;
            }
        }, 0, 45, TimeUnit.MILLISECONDS);

        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            simulation.shutdownNow();
            server.stop(0);
        }, "ekf-shutdown"));

        server.start();
        System.out.println("EKF comparison: http://127.0.0.1:" + port);
    }

    private static void handle(HttpExchange exchange) throws IOException {
        try (exchange) {
            try {
                String method = exchange.getRequestMethod();
                String route = exchange.getRequestURI().getPath();

                if ("GET".equals(method) && "/api/state".equals(route)) {
                    send(exchange, 200, "application/json; charset=utf-8",
                        COMPARISON.snapshotJson());
                    return;
                }
                if ("GET".equals(method)) {
                    Path sourcePath = modelSourcePath(route);
                    if (sourcePath != null) {
                        serveModelSource(exchange, sourcePath);
                        return;
                    }
                }
                if ("GET".equals(method) && "/".equals(route)) {
                    servePage(exchange);
                    return;
                }
                if ("POST".equals(method)) {
                    handlePost(exchange, route);
                    return;
                }
                sendJson(exchange, 404, "{\"error\":\"Route not found\"}");
            } catch (IllegalArgumentException error) {
                sendJson(
                    exchange,
                    400,
                    "{\"error\":\"" + escape(error.getMessage()) + "\"}"
                );
            }
        }
    }

    private static void servePage(HttpExchange exchange) throws IOException {
        if (!Files.isRegularFile(HTML_PATH)) {
            sendJson(exchange, 404, "{\"error\":\"Dashboard HTML file was not found\"}");
            return;
        }
        byte[] body = Files.readAllBytes(HTML_PATH);
        exchange.getResponseHeaders().set("Content-Type", "text/html; charset=utf-8");
        exchange.getResponseHeaders().set("Cache-Control", "no-store");
        exchange.sendResponseHeaders(200, body.length);
        exchange.getResponseBody().write(body);
    }

    private static Path modelSourcePath(String route) {
        return switch (route) {
            case "/api/model-source/standard" ->
                Path.of("src", "java", "research", "ekf", "StandardEKF.java");
            case "/api/model-source/optimized" ->
                Path.of("src", "java", "research", "ekf", "OptimizedLightweightFilter.java");
            case "/api/model-source/ukf" ->
                Path.of("src", "java", "research", "ekf", "CoordinatedTurnUKF.java");
            case "/api/model-source/smoother" ->
                Path.of("src", "java", "research", "ekf", "LearnedResidualSmoother.java");
            default -> null;
        };
    }

    private static void serveModelSource(HttpExchange exchange, Path sourcePath)
        throws IOException {
        if (!Files.isRegularFile(sourcePath)) {
            sendJson(exchange, 404, "{\"error\":\"Model source file was not found\"}");
            return;
        }
        send(
            exchange,
            200,
            "text/plain; charset=utf-8",
            new String(Files.readAllBytes(sourcePath), StandardCharsets.UTF_8)
        );
    }

    private static void handlePost(HttpExchange exchange, String route) throws IOException {
        String requestBody = new String(
            exchange.getRequestBody().readAllBytes(),
            StandardCharsets.UTF_8
        );
        Map<String, Object> payload = requestBody.isBlank()
            ? Map.of()
            : new JsonObjectParser(requestBody).parse();

        switch (route) {
            case "/api/reset" -> {
                Object pathValue = payload.get("path");
                Object benchmarkValue = payload.get("benchmark");
                if (pathValue != null && !(pathValue instanceof String)) {
                    throw new IllegalArgumentException("'path' must be a string.");
                }
                if (benchmarkValue != null && !(benchmarkValue instanceof Boolean)) {
                    throw new IllegalArgumentException("'benchmark' must be a boolean.");
                }
                String path = pathValue == null ? "Figure Eight" : (String) pathValue;
                boolean benchmark = benchmarkValue != null && (Boolean) benchmarkValue;
                COMPARISON.reset(path, benchmark);
                sendJson(exchange, 200, "{\"ok\":true}");
            }
            case "/api/glitch" -> {
                COMPARISON.injectGlitch();
                sendJson(exchange, 200, "{\"ok\":true}");
            }
            case "/api/stress" -> {
                COMPARISON.stress();
                sendJson(exchange, 200, "{\"ok\":true}");
            }
            default -> sendJson(exchange, 404, "{\"error\":\"Route not found\"}");
        }
    }

    private static void sendJson(HttpExchange exchange, int status, String body)
        throws IOException {
        send(exchange, status, "application/json; charset=utf-8", body);
    }

    private static void send(
        HttpExchange exchange,
        int status,
        String contentType,
        String body
    ) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", contentType);
        exchange.getResponseHeaders().set("Cache-Control", "no-store");
        exchange.sendResponseHeaders(status, bytes.length);
        exchange.getResponseBody().write(bytes);
    }

    private static String escape(String value) {
        StringBuilder escaped = new StringBuilder(value.length());
        for (int i = 0; i < value.length(); i++) {
            char character = value.charAt(i);
            switch (character) {
                case '"' -> escaped.append("\\\"");
                case '\\' -> escaped.append("\\\\");
                case '\n' -> escaped.append("\\n");
                case '\r' -> escaped.append("\\r");
                case '\t' -> escaped.append("\\t");
                default -> {
                    if (character >= 0x20) {
                        escaped.append(character);
                    }
                }
            }
        }
        return escaped.toString();
    }

    private static final class JsonObjectParser {
        private final String input;
        private int index;

        private JsonObjectParser(String input) {
            this.input = input;
        }

        private Map<String, Object> parse() {
            skipWhitespace();
            expect('{');
            skipWhitespace();
            Map<String, Object> result = new LinkedHashMap<>();
            if (consume('}')) {
                ensureEnd();
                return result;
            }

            while (true) {
                skipWhitespace();
                String key = parseString();
                skipWhitespace();
                expect(':');
                skipWhitespace();
                result.put(key, parseValue());
                skipWhitespace();
                if (consume('}')) {
                    ensureEnd();
                    return result;
                }
                expect(',');
            }
        }

        private Object parseValue() {
            if (index >= input.length()) {
                throw invalidJson();
            }
            char character = input.charAt(index);
            if (character == '"') {
                return parseString();
            }
            if (startsWith("true")) {
                index += 4;
                return Boolean.TRUE;
            }
            if (startsWith("false")) {
                index += 5;
                return Boolean.FALSE;
            }
            if (startsWith("null")) {
                index += 4;
                return null;
            }
            throw invalidJson();
        }

        private String parseString() {
            expect('"');
            StringBuilder value = new StringBuilder();
            while (index < input.length()) {
                char character = input.charAt(index++);
                if (character == '"') {
                    return value.toString();
                }
                if (character < 0x20) {
                    throw invalidJson();
                }
                if (character != '\\') {
                    value.append(character);
                    continue;
                }
                if (index >= input.length()) {
                    throw invalidJson();
                }
                char escaped = input.charAt(index++);
                switch (escaped) {
                    case '"', '\\', '/' -> value.append(escaped);
                    case 'b' -> value.append('\b');
                    case 'f' -> value.append('\f');
                    case 'n' -> value.append('\n');
                    case 'r' -> value.append('\r');
                    case 't' -> value.append('\t');
                    case 'u' -> value.append(parseUnicodeEscape());
                    default -> throw invalidJson();
                }
            }
            throw invalidJson();
        }

        private char parseUnicodeEscape() {
            if (index + 4 > input.length()) {
                throw invalidJson();
            }
            try {
                char result = (char) Integer.parseInt(input.substring(index, index + 4), 16);
                index += 4;
                return result;
            } catch (NumberFormatException error) {
                throw invalidJson();
            }
        }

        private boolean startsWith(String value) {
            return input.startsWith(value, index);
        }

        private boolean consume(char expected) {
            if (index < input.length() && input.charAt(index) == expected) {
                index++;
                return true;
            }
            return false;
        }

        private void expect(char expected) {
            if (!consume(expected)) {
                throw invalidJson();
            }
        }

        private void skipWhitespace() {
            while (index < input.length() && Character.isWhitespace(input.charAt(index))) {
                index++;
            }
        }

        private void ensureEnd() {
            skipWhitespace();
            if (index != input.length()) {
                throw invalidJson();
            }
        }

        private IllegalArgumentException invalidJson() {
            return new IllegalArgumentException("Invalid JSON request body.");
        }
    }
}
