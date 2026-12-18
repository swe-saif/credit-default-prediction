<?php

declare(strict_types=1);

namespace App\Ml;

/**
 * The Python model service (ml-service/app.py), reached over the Docker network.
 */
interface MlClient
{
    /**
     * Send one applicant's 15 inputs to POST /predict.
     *
     * @param array<string, mixed> $features
     * @return array{status: int, body: array<string, mixed>} status 0 means the service could not be reached
     */
    public function predict(array $features): array;

    /**
     * GET /health of the model service, or null when it cannot be reached.
     *
     * @return array<string, mixed>|null
     */
    public function health(): ?array;
}
