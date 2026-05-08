<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;

class BananaScan extends Model
{
    protected $fillable = [
        'image_path',
        'original_filename',
        'result_class',
        'confidence',
        'probabilities',
    ];

    protected $casts = [
        'probabilities' => 'array',
        'confidence'    => 'float',
    ];

    /**
     * Confidence as a percentage string, e.g. "97.12%"
     */
    public function getConfidencePercentAttribute(): string
    {
        return number_format($this->confidence * 100, 2) . '%';
    }

    /**
     * Badge color based on class
     */
    public function getBadgeColorAttribute(): string
    {
        return match ($this->result_class) {
            'Ripe'     => 'green',
            'Unripe'   => 'blue',
            'Overripe' => 'yellow',
            'Rotten'   => 'red',
            default    => 'gray',
        };
    }
}
