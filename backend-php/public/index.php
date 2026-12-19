<?php

declare(strict_types=1);

use App\App;
use App\Config;
use App\Database;
use App\Http\Request;
use App\Ml\HttpMlClient;

require __DIR__ . '/../vendor/autoload.php';

// Front controller: every request to the web server is routed here (see the Apache config in the Dockerfile).
$config = Config::fromEnvironment();
$app = new App($config, new Database($config->dbPath), new HttpMlClient($config->mlServiceUrl));
$app->handle(Request::fromGlobals())->send();
