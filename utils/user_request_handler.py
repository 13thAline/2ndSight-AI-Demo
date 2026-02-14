"""
EcoSharp AI - User Input API Handler
Handles JSON requests with latitude, longitude, and date
Fetches satellite data and processes analysis
"""

import json
from datetime import datetime, timedelta
import requests
from typing import Dict, List, Tuple, Any
import numpy as np
import os

class UserRequestHandler:
    """
    Process user requests in JSON format
    
    Expected Input:
    {
        "latitude": 21.9,
        "longitude": 89.0,
        "date": "2026-02-01",
        "date_range_days": 30,
        "analysis_type": ["deforestation", "water_pollution", "disaster_risk"],
        "region_name": "Sundarbans"
    }
    """
    
    def __init__(self):
        self.sentinel_hub_url = "https://services.sentinel-hub.com/ogc/wms"
        self.landsat_url = "https://earthexplorer.usgs.gov/api"
        
    def parse_user_request(self, json_input: str) -> Dict[str, Any]:
        """Parse and validate user JSON input"""
        try:
            data = json.loads(json_input)
            
            # Validate required fields
            required = ['latitude', 'longitude', 'date']
            for field in required:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Set defaults
            data.setdefault('date_range_days', 30)
            data.setdefault('analysis_type', ['all'])
            data.setdefault('region_name', 'Unknown Region')
            data.setdefault('cloud_tolerance', 30)  # Max 30% clouds
            
            # Validate coordinates
            if not (-90 <= data['latitude'] <= 90):
                raise ValueError("Invalid latitude (must be -90 to 90)")
            if not (-180 <= data['longitude'] <= 180):
                raise ValueError("Invalid longitude (must be -180 to 180)")
            
            # Parse date
            data['date_obj'] = datetime.strptime(data['date'], '%Y-%m-%d')
            
            print(f"✅ Request parsed successfully:")
            print(f"   Location: ({data['latitude']}, {data['longitude']})")
            print(f"   Date: {data['date']}")
            print(f"   Analysis: {data['analysis_type']}")
            
            return data
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}")
        except Exception as e:
            raise ValueError(f"Error parsing request: {e}")
    
    def fetch_satellite_images(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fetch satellite images based on user coordinates and date
        Returns current image and historical image for comparison
        """
        lat = request_data['latitude']
        lon = request_data['longitude']
        date = request_data['date_obj']
        cloud_tolerance = request_data['cloud_tolerance']
        
        print(f"\n📡 Fetching satellite images...")
        print(f"   Coordinates: {lat}, {lon}")
        print(f"   Date: {date.strftime('%Y-%m-%d')}")
        
        # Calculate bounding box (approx 10km x 10km area)
        lat_offset = 0.05  # ~5.5 km
        lon_offset = 0.05
        
        bbox = {
            'min_lat': lat - lat_offset,
            'max_lat': lat + lat_offset,
            'min_lon': lon - lon_offset,
            'max_lon': lon + lon_offset
        }
        
        # Fetch current image (user's requested date)
        current_image = self._fetch_sentinel2_image(
            bbox, date, cloud_tolerance
        )
        
        # Fetch historical image (same date, previous year)
        historical_date = date - timedelta(days=365)
        historical_image = self._fetch_sentinel2_image(
            bbox, historical_date, cloud_tolerance
        )
        
        return {
            'current': current_image,
            'historical': historical_image,
            'bbox': bbox,
            'metadata': {
                'current_date': date.strftime('%Y-%m-%d'),
                'historical_date': historical_date.strftime('%Y-%m-%d'),
                'cloud_cover_current': current_image.get('cloud_pct', 0),
                'cloud_cover_historical': historical_image.get('cloud_pct', 0)
            }
        }
    
    def _fetch_sentinel2_image(self, bbox: Dict[str, float], date: datetime, 
                               cloud_max: int) -> Dict[str, Any]:
        """
        Fetch Sentinel-2 image from ESA Copernicus Hub
        
        In production, this would use sentinelsat library:
        from sentinelsat import SentinelAPI
        
        For hackathon demo, we'll simulate or use pre-downloaded images
        """
        
        # PRODUCTION CODE (uncomment when you have credentials):
        """
        from sentinelsat import SentinelAPI
        
        api = SentinelAPI(
            user='your_username',
            password='your_password',
            api_url='https://scihub.copernicus.eu/dhus'
        )
        
        # Search for products
        products = api.query(
            area=f'POLYGON(({bbox["min_lon"]} {bbox["min_lat"]}, '
                 f'{bbox["max_lon"]} {bbox["min_lat"]}, '
                 f'{bbox["max_lon"]} {bbox["max_lat"]}, '
                 f'{bbox["min_lon"]} {bbox["max_lat"]}, '
                 f'{bbox["min_lon"]} {bbox["min_lat"]}))',
            date=(date - timedelta(days=5), date + timedelta(days=5)),
            platformname='Sentinel-2',
            cloudcoverpercentage=(0, cloud_max)
        )
        
        # Download the best image
        if products:
            # Get product with lowest cloud cover
            best_product = min(products.items(), 
                             key=lambda x: x[1]['cloudcoverpercentage'])
            api.download(best_product[0])
            return {'path': f'downloaded_{best_product[0]}.zip',
                    'cloud_pct': best_product[1]['cloudcoverpercentage']}
        """
        
        # DEMO/HACKATHON CODE:
        # Use pre-downloaded images based on region
        region_name = self._get_region_from_coords(bbox)
        
        demo_image_path = f"./sample_data/raw/{region_name}_{date.year}.jpg"
        
        if os.path.exists(demo_image_path):
            return {
                'path': demo_image_path,
                'cloud_pct': 10,  # Simulated
                'source': 'local_demo'
            }
        else:
            # Use synthetic data as fallback
            print(f"   ⚠️ Using synthetic data (no real image found)")
            return {
                'path': './sample_data/raw/synthetic_satellite.jpg',
                'cloud_pct': 15,
                'source': 'synthetic'
            }
    
    def _get_region_from_coords(self, bbox: Dict[str, float]) -> str:
        """Identify region from coordinates"""
        lat = (bbox['min_lat'] + bbox['max_lat']) / 2
        lon = (bbox['min_lon'] + bbox['max_lon']) / 2
        
        # India regions (approximate)
        if 21.5 <= lat <= 22.5 and 88.5 <= lon <= 89.5:
            return "sundarbans"
        elif 19.5 <= lat <= 20.0 and 85.0 <= lon <= 85.5:
            return "chilika"
        elif 20.0 <= lat <= 20.5 and 85.5 <= lon <= 86.0:
            return "bhubaneswar"
        else:
            return "india_generic"
    
    def process_request(self, json_input: str):
        """
        Main processing function
        
        Usage:
        >>> handler = UserRequestHandler()
        >>> result = handler.process_request('''
        ... {
        ...     "latitude": 21.9,
        ...     "longitude": 89.0,
        ...     "date": "2026-02-01",
        ...     "region_name": "Sundarbans"
        ... }
        ... ''')
        """
        # Parse request
        request_data = self.parse_user_request(json_input)
        
        # Fetch satellite images
        images = self.fetch_satellite_images(request_data)
        
        return {
            'request': request_data,
            'images': images,
            'status': 'ready_for_analysis'
        }


# Example usage
def demo_user_request():
    """Demo of handling user JSON input"""
    
    # Example 1: Sundarbans deforestation check
    sundarbans_request = '''
    {
        "latitude": 21.9,
        "longitude": 89.0,
        "date": "2026-02-01",
        "region_name": "Sundarbans Mangroves",
        "analysis_type": ["deforestation", "disaster_risk"]
    }
    '''
    
    # Example 2: Chilika water pollution check
    chilika_request = '''
    {
        "latitude": 19.7,
        "longitude": 85.3,
        "date": "2026-01-15",
        "region_name": "Chilika Lake",
        "analysis_type": ["water_pollution", "microplastics"]
    }
    '''
    
    # Example 3: Bhubaneswar urban monitoring
    bhubaneswar_request = '''
    {
        "latitude": 20.27,
        "longitude": 85.84,
        "date": "2026-02-10",
        "region_name": "Bhubaneswar City",
        "analysis_type": ["urban_expansion", "air_quality"]
    }
    '''
    
    handler = UserRequestHandler()
    
    print("=" * 60)
    print("DEMO: Processing User Requests")
    print("=" * 60)
    
    # Process Sundarbans request
    print("\n1️⃣ SUNDARBANS REQUEST:")
    result1 = handler.process_request(sundarbans_request)
    print(f"   Status: {result1['status']}")
    
    # Process Chilika request  
    print("\n2️⃣ CHILIKA REQUEST:")
    result2 = handler.process_request(chilika_request)
    print(f"   Status: {result2['status']}")
    
    return result1, result2


if __name__ == "__main__":
    demo_user_request()
