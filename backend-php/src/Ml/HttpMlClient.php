<?php

declare(strict_types=1);

namespace App\Ml;

/**
 * MlClient that calls the Flask model service with cURL.
 */
final class HttpMlClient implements MlClient
{
    public function __construct(private readonly string $baseUrl, private readonly int $timeoutSeconds = 10)
    {
    }

    public function predict(array $features): array
    {
        $payload = json_encode($features, JSON_PRESERVE_ZERO_FRACTION);

        return $this->request('POST', '/predict', $payload === false ? '{}' : $payload);
    }

    public function health(): ?array
    {
        $result = $this->request('GET', '/health');

        return $result['status'] === 200 ? $result['body'] : null;
    }

    /**
     * @return array{status: int, body: array<string, mixed>}
     */
    private function request(string $method, string $path, ?string $body = null): array
    {
        $handle = curl_init($this->baseUrl . $path);
        if ($handle === false) {
            return ['status' => 0, 'body' => []];
        }
        curl_setopt_array($handle, [
            CURLOPT_CUSTOMREQUEST => $method,
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_TIMEOUT => $this->timeoutSeconds,
            CURLOPT_CONNECTTIMEOUT => 3,
            CURLOPT_HTTPHEADER => ['Content-Type: application/json', 'Accept: application/json'],
        ]);
        if ($body !== null) {
            curl_setopt($handle, CURLOPT_POSTFIELDS, $body);
        }
        $raw = curl_exec($handle);
        $status = (int) curl_getinfo($handle, CURLINFO_RESPONSE_CODE);
        curl_close($handle);
        if (!is_string($raw)) {
            return ['status' => 0, 'body' => []];
        }
        $decoded = json_decode($raw, true);

        /** @var array<string, mixed> $decodedBody */
        $decodedBody = is_array($decoded) ? $decoded : [];

        return ['status' => $status, 'body' => $decodedBody];
    }
}
