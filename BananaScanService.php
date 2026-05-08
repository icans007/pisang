<?php

namespace App\Services;

use Illuminate\Http\UploadedFile;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Log;

class BananaScanService
{
    protected string $apiUrl;

    public function __construct()
    {
        // Set BANANA_API_URL=http://127.0.0.1:5000 in your .env
        $this->apiUrl = rtrim(config('services.banana_api.url', 'http://127.0.0.1:5000'), '/');
    }

    /**
     * Send an image to the Flask API and return the prediction result.
     *
     * @param  UploadedFile  $image
     * @return array{success: bool, class?: string, confidence?: float, probabilities?: array, error?: string}
     */
    public function classify(UploadedFile $image): array
    {
        try {
            $response = Http::timeout(30)
                ->attach('image', file_get_contents($image->getRealPath()), $image->getClientOriginalName())
                ->post("{$this->apiUrl}/predict");

            if ($response->successful()) {
                return $response->json();
            }

            Log::error('BananaScan API error', [
                'status' => $response->status(),
                'body'   => $response->body(),
            ]);

            return ['success' => false, 'error' => 'API returned status ' . $response->status()];

        } catch (\Exception $e) {
            Log::error('BananaScan API exception', ['message' => $e->getMessage()]);
            return ['success' => false, 'error' => $e->getMessage()];
        }
    }

    /**
     * Check whether the Flask API is reachable.
     */
    public function health(): bool
    {
        try {
            return Http::timeout(5)->get("{$this->apiUrl}/health")->successful();
        } catch (\Exception) {
            return false;
        }
    }
}
