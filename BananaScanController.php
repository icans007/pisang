<?php

namespace App\Http\Controllers;

use App\Services\BananaScanService;
use Illuminate\Http\Request;
use Illuminate\Http\JsonResponse;

class BananaScanController extends Controller
{
    public function __construct(protected BananaScanService $scanner) {}

    /**
     * POST /banana/scan
     * Expects multipart form with field: image (JPEG/PNG)
     */
    public function scan(Request $request): JsonResponse
    {
        $request->validate([
            'image' => 'required|image|mimes:jpeg,png,jpg,webp|max:10240', // max 10 MB
        ]);

        $result = $this->scanner->classify($request->file('image'));

        if (! ($result['success'] ?? false)) {
            return response()->json([
                'message' => $result['error'] ?? 'Classification failed',
            ], 422);
        }

        return response()->json([
            'class'         => $result['class'],
            'confidence'    => $result['confidence'],
            'probabilities' => $result['probabilities'],
        ]);
    }
}
