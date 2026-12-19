<?php

declare(strict_types=1);

namespace App\Http;

/**
 * Minimal method + path router. Path parameters are written as {name} and match one path segment.
 */
final class Router
{
    /** @var list<array{method: string, pattern: string, handler: callable}> */
    private array $routes = [];

    public function add(string $method, string $path, callable $handler): void
    {
        $pattern = '#^' . preg_replace('#\{(\w+)\}#', '(?P<$1>[^/]+)', $path) . '$#';
        $this->routes[] = ['method' => strtoupper($method), 'pattern' => $pattern, 'handler' => $handler];
    }

    public function dispatch(Request $request): Response
    {
        $path = rtrim($request->path, '/') ?: '/';
        $pathMatched = false;
        foreach ($this->routes as $route) {
            if (preg_match($route['pattern'], $path, $match) !== 1) {
                continue;
            }
            $pathMatched = true;
            if ($route['method'] !== $request->method) {
                continue;
            }
            $params = array_filter($match, 'is_string', ARRAY_FILTER_USE_KEY);

            return ($route['handler'])($request, $params);
        }

        return $pathMatched
            ? Response::error(405, 'Method not allowed')
            : Response::error(404, 'Not found');
    }
}
