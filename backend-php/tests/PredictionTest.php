<?php

declare(strict_types=1);

namespace App\Tests;

final class PredictionTest extends ApiTestCase
{
    public function testPredictionForCatalogApplicantIsSaved(): void
    {
        $token = $this->login();

        $created = $this->call('POST', '/api/predictions', ['applicant_id' => 1], $this->bearer($token));

        self::assertSame(201, $created->status);
        self::assertSame(1, $created->body['applicant_id']);
        self::assertContains($created->body['prediction'], [0, 1]);
        self::assertSame((int) ($created->body['probability'] >= $created->body['threshold']), $created->body['prediction']);
        self::assertCount(15, $this->ml->calls[0]);

        $list = $this->call('GET', '/api/predictions', null, $this->bearer($token));
        self::assertCount(1, $list->body['data']);

        $one = $this->call('GET', '/api/predictions/' . $created->body['id'], null, $this->bearer($token));
        self::assertSame(200, $one->status);
    }

    public function testPredictionsNeedLoginAndAreOnlyVisibleToTheirOwner(): void
    {
        self::assertSame(401, $this->call('POST', '/api/predictions', ['applicant_id' => 1])->status);

        $owner = $this->login('owner@example.com');
        $other = $this->login('other@example.com');
        $created = $this->call('POST', '/api/predictions', ['applicant_id' => 2], $this->bearer($owner));

        $seenByOther = $this->call('GET', '/api/predictions/' . $created->body['id'], null, $this->bearer($other));
        self::assertSame(404, $seenByOther->status);
        self::assertSame([], $this->call('GET', '/api/predictions', null, $this->bearer($other))->body['data']);
    }

    public function testManualFeaturesAreCheckedBeforeCallingTheModel(): void
    {
        $token = $this->login();

        $missing = $this->call('POST', '/api/predictions', ['features' => ['EXT_SOURCE_2' => 0.5]], $this->bearer($token));
        self::assertSame(422, $missing->status);
        self::assertSame([], $this->ml->calls);

        $applicant = $this->call('GET', '/api/applicants/1')->body['features'];
        $applicant['AMT_CREDIT'] = 'a lot';
        $wrongType = $this->call('POST', '/api/predictions', ['features' => $applicant], $this->bearer($token));
        self::assertSame(422, $wrongType->status);
        self::assertContains('AMT_CREDIT must be a number', $wrongType->body['detail']);
    }

    public function testModelServiceErrorsAreReported(): void
    {
        $token = $this->login();

        $this->ml->status = 400;
        self::assertSame(422, $this->call('POST', '/api/predictions', ['applicant_id' => 1], $this->bearer($token))->status);

        $this->ml->online = false;
        self::assertSame(503, $this->call('POST', '/api/predictions', ['applicant_id' => 1], $this->bearer($token))->status);
        self::assertSame([], $this->call('GET', '/api/predictions', null, $this->bearer($token))->body['data']);
    }

    public function testQuickPredictWithoutLoginIsNotSaved(): void
    {
        $features = $this->call('GET', '/api/applicants/1')->body['features'];

        $response = $this->call('POST', '/api/predict', $features);

        self::assertSame(200, $response->status);
        self::assertArrayHasKey('probability', $response->body);
        self::assertSame(400, $this->call('POST', '/api/predict', null)->status);
    }

    public function testHealthReportsModelServiceState(): void
    {
        self::assertSame('ok', $this->call('GET', '/api/health')->body['ml_service']);

        $this->ml->online = false;
        self::assertSame('unreachable', $this->call('GET', '/api/health')->body['ml_service']);
    }
}
