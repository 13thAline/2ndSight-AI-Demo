"""
EcoSharp AI - Flask API Server
Provides REST API endpoints for frontend integration
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from complete_integration import EcoSharpComplete
import json
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend access

# Initialize EcoSharp AI (singleton pattern)
ecosharp = None

def get_ecosharp():
    """Lazy initialization of EcoSharp AI"""
    global ecosharp
    if ecosharp is None:
        print("🚀 Initializing EcoSharp AI...")
        ecosharp = EcoSharpComplete()
    return ecosharp


@app.route('/', methods=['GET'])
def home():
    """API documentation endpoint"""
    return jsonify({
        'name': 'EcoSharp AI API',
        'version': '1.0',
        'description': 'AI-powered environmental monitoring system',
        'endpoints': {
            '/health': 'GET - Health check',
            '/analyze': 'POST - Run environmental analysis',
            '/results/<filename>': 'GET - Download analysis report'
        },
        'example_request': {
            'url': '/analyze',
            'method': 'POST',
            'body': {
                'latitude': 21.9,
                'longitude': 89.0,
                'date': '2026-02-01',
                'region_name': 'Sundarbans'
            }
        }
    })


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'EcoSharp AI',
        'version': '1.0'
    })


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Main analysis endpoint
    
    Request body:
    {
        "latitude": 21.9,
        "longitude": 89.0,
        "date": "2026-02-01",
        "region_name": "Sundarbans",
        "analysis_type": ["deforestation", "water_pollution"],  // optional
        "cloud_tolerance": 30  // optional
    }
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        # Validate required fields
        required_fields = ['latitude', 'longitude', 'date', 'region_name']
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                'error': 'Missing required fields',
                'missing': missing_fields
            }), 400
        
        # Convert to JSON string for complete_integration
        json_input = json.dumps(data)
        
        # Run analysis
        print(f"📡 Processing request for {data['region_name']}...")
        eco = get_ecosharp()
        result = eco.analyze_from_json(json_input)
        
        # Add request metadata
        result['request_metadata'] = {
            'timestamp': datetime.now().isoformat(),
            'api_version': '1.0'
        }
        
        print(f"✅ Analysis complete for {data['region_name']}")
        
        return jsonify(result), 200
        
    except json.JSONDecodeError:
        return jsonify({'error': 'Invalid JSON format'}), 400
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'message': str(e)
        }), 500


@app.route('/results/<filename>', methods=['GET'])
def get_result(filename):
    """Download analysis result file"""
    try:
        results_dir = './results/api_outputs'
        return send_from_directory(results_dir, filename, as_attachment=True)
    except FileNotFoundError:
        return jsonify({'error': 'File not found'}), 404


@app.route('/regions', methods=['GET'])
def get_regions():
    """Get list of supported regions"""
    return jsonify({
        'regions': [
            {
                'name': 'Sundarbans Mangroves',
                'latitude': 21.9,
                'longitude': 89.0,
                'specialties': ['mangrove_health', 'deforestation', 'cyclone_risk']
            },
            {
                'name': 'Chilika Lake',
                'latitude': 19.7,
                'longitude': 85.3,
                'specialties': ['water_pollution', 'microplastics']
            },
            {
                'name': 'Bhubaneswar City',
                'latitude': 20.27,
                'longitude': 85.84,
                'specialties': ['flood_risk', 'urban_expansion']
            }
        ]
    })


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🌍 ECOSHARP AI - API SERVER")
    print("="*70)
    print("\n📡 Starting Flask API server...")
    print("🔗 API will be available at: http://localhost:5000")
    print("\n📚 Endpoints:")
    print("   GET  /           - API documentation")
    print("   GET  /health     - Health check")
    print("   POST /analyze    - Run analysis")
    print("   GET  /regions    - List supported regions")
    print("\n💡 Test with curl:")
    print('   curl -X POST http://localhost:5000/analyze \\')
    print('     -H "Content-Type: application/json" \\')
    print('     -d \'{"latitude": 21.9, "longitude": 89.0, "date": "2026-02-01", "region_name": "Sundarbans"}\'')
    print("\n" + "="*70 + "\n")
    
    # Run server
    app.run(
        host='0.0.0.0',  # Accessible from network
        port=5000,
        debug=True  # Enable hot reload during development
    )
