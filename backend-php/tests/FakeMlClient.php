<?php

declare(strict_types=1);

namespace App\Tests;

use App\Ml\MlClient;

/**
 * Stands in for the Python model service so the PHP tests run without it.
 */
final class FakeMlClient implements MlClient
{
    public bool $online = true;
    public int $status = 200;

    /** @var list<array<string, mixed>> */
    public array $calls = [];

    public function predict(array $features): array
    {
        $this->calls[] = $features;
        if (!$this->online) {
            return ['status' => 0, 'body' => []];
        }
        if ($this->status !== 200) {
            return ['status' => $this->status, 'body' => ['error' => 'Invalid input', 'detail' => ['EXT_SOURCE_2 is required']]];
        }
        $probability = is_float($features['EXT_SOURCE_2'] ?? null) && $features['EXT_SOURCE_2'] < 0.5 ? 0.31 : 0.07;

        return ['status' => 200, 'body' => [
            'prediction' => $probability >= 0.2 ? 1 : 0,
            'label' => $probability >= 0.2 ? 'Higher default risk' : 'Lower default risk',
            'probability' => $probability,
            'probabilities' => [1 - $probability, $probability],
            'threshold' => 0.2,
            'task' => 'classification',
            'model_version' => 'test',
            'disclaimer' => 'Research/teaching prototype only. Not a lending decision.',
        ]];
    }

    public function health(): ?array
    {
        return $this->online ? ['status' => 'ok', 'model_version' => 'test'] : null;
    }
}
