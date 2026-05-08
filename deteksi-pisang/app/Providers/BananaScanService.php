<?php

namespace App\Services;

use Illuminate\Http\UploadedFile;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Log;

class BananaScanService
{
    protected string $baseUrl;
    protected int    $timeout;

    public function __construct()
    {
        $this->baseUrl = rtrim(config('services.banana_api.url'), '/');
        $this->timeout = config('services.banana_api.timeout', 30);
    }

    /**
     * Classify a banana image by sending it to the Flask API.
     *
     * @return array{success: bool, class?: string, confidence?: float, probabilities?: array, error?: string}
     */
    public function classify(UploadedFile $image): array
    {
        try {
            $response = Http::timeout($this->timeout)
                ->attach(
                    'image',
                    file_get_contents($image->getRealPath()),
                    $image->getClientOriginalName()
                )
                ->post("{$this->baseUrl}/predict");

            if ($response->successful()) {
                return $response->json();
            }

            Log::error('[BananaScan] API error', [
                'status' => $response->status(),
                'body'   => $response->body(),
            ]);

            return [
                'success' => false,
                'error'   => "Flask API responded with HTTP {$response->status()}",
            ];
        } catch (\Illuminate\Http\Client\ConnectionException $e) {
            Log::error('[BananaScan] Cannot connect to Flask API', ['message' => $e->getMessage()]);
            return [
                'success' => false,
                'error'   => 'Tidak dapat terhubung ke Flask API. Pastikan server Python sudah berjalan.',
            ];
        } catch (\Exception $e) {
            Log::error('[BananaScan] Unexpected error', ['message' => $e->getMessage()]);
            return ['success' => false, 'error' => $e->getMessage()];
        }
    }

    /**
     * Ping the Flask API health endpoint.
     */
    public function isHealthy(): bool
    {
        try {
            $response = Http::timeout(5)->get("{$this->baseUrl}/health");
            return $response->successful() && ($response->json('status') === 'ok');
        } catch (\Exception) {
            return false;
        }
    }
}
