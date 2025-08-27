"""EMA Data Processing Module for TMS Scheduling.

This module handles the ingestion, processing, and validation of Ecological 
Momentary Assessment (EMA) data from various sources including REDCap, 
custom surveys, and mobile applications.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union, Any
from enum import Enum
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field, validator
import json
import asyncio
import httpx
from pathlib import Path

from .common_utils.logging_config import get_logger

logger = get_logger(__name__)


class EMAResponseType(str, Enum):
    """Types of EMA responses."""
    MOOD_SCALE = "mood_scale"
    SYMPTOM_RATING = "symptom_rating"
    SLEEP_QUALITY = "sleep_quality"
    MEDICATION_ADHERENCE = "medication_adherence"
    SIDE_EFFECTS = "side_effects"
    DAILY_FUNCTIONING = "daily_functioning"
    STRESS_LEVEL = "stress_level"
    ENERGY_LEVEL = "energy_level"
    ANXIETY_LEVEL = "anxiety_level"
    DEPRESSION_SEVERITY = "depression_severity"


class EMASourceType(str, Enum):
    """EMA data source types."""
    REDCAP = "redcap"
    MOBILE_APP = "mobile_app"
    WEB_PORTAL = "web_portal"
    SMS = "sms"
    EMAIL = "email"
    CUSTOM_API = "custom_api"


@dataclass
class EMAResponse:
    """Individual EMA response data structure."""
    participant_id: str
    response_id: str
    timestamp: datetime
    response_type: EMAResponseType
    value: Union[int, float, str]
    scale_min: Optional[int] = None
    scale_max: Optional[int] = None
    source: EMASourceType = EMASourceType.MOBILE_APP
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def normalize_value(self) -> float:
        """Normalize response value to 0-1 scale."""
        if isinstance(self.value, str):
            # Handle categorical responses
            if self.value.lower() in ['yes', 'true', 'high', 'severe']:
                return 1.0
            elif self.value.lower() in ['no', 'false', 'low', 'mild']:
                return 0.0
            elif self.value.lower() in ['maybe', 'moderate', 'medium']:
                return 0.5
            else:
                return 0.0
                
        if self.scale_min is not None and self.scale_max is not None:
            return (float(self.value) - self.scale_min) / (self.scale_max - self.scale_min)
        
        # Assume 0-10 scale if not specified
        return min(max(float(self.value) / 10.0, 0.0), 1.0)


class EMADataRequest(BaseModel):
    """Request model for EMA data processing."""
    participant_id: str = Field(..., description="Unique participant identifier")
    start_date: datetime = Field(..., description="Start date for data retrieval")
    end_date: datetime = Field(..., description="End date for data retrieval")
    response_types: Optional[List[EMAResponseType]] = Field(
        None, description="Specific response types to retrieve"
    )
    source: Optional[EMASourceType] = Field(
        None, description="Data source filter"
    )
    
    @validator('end_date')
    def end_date_after_start_date(cls, v, values):
        if 'start_date' in values and v <= values['start_date']:
            raise ValueError('end_date must be after start_date')
        return v


class EMADataResponse(BaseModel):
    """Response model for processed EMA data."""
    participant_id: str
    total_responses: int
    date_range: Dict[str, datetime]
    response_summary: Dict[str, Any]
    mood_trends: Dict[str, float]
    scheduling_recommendations: Dict[str, Any]
    data_quality_score: float


class EMAProcessor:
    """Main EMA data processor class."""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.cache = {}
        self.response_validators = {
            EMAResponseType.MOOD_SCALE: self._validate_mood_response,
            EMAResponseType.SYMPTOM_RATING: self._validate_symptom_response,
            EMAResponseType.SLEEP_QUALITY: self._validate_sleep_response,
        }
        
    async def process_ema_data(self, request: EMADataRequest) -> EMADataResponse:
        """Process EMA data for a participant within specified date range."""
        logger.info(f"Processing EMA data for participant {request.participant_id}")
        
        # Retrieve raw EMA responses
        responses = await self._retrieve_ema_responses(request)
        
        # Validate and clean data
        valid_responses = self._validate_responses(responses)
        
        # Calculate data quality score
        quality_score = self._calculate_data_quality(valid_responses, request)
        
        # Analyze mood trends
        mood_trends = self._analyze_mood_trends(valid_responses)
        
        # Generate scheduling recommendations
        recommendations = self._generate_scheduling_recommendations(
            valid_responses, mood_trends
        )
        
        # Create summary statistics
        response_summary = self._create_response_summary(valid_responses)
        
        return EMADataResponse(
            participant_id=request.participant_id,
            total_responses=len(valid_responses),
            date_range={
                "start": request.start_date,
                "end": request.end_date
            },
            response_summary=response_summary,
            mood_trends=mood_trends,
            scheduling_recommendations=recommendations,
            data_quality_score=quality_score
        )
    
    async def _retrieve_ema_responses(self, request: EMADataRequest) -> List[EMAResponse]:
        """Retrieve EMA responses from various sources."""
        responses = []
        
        # Load from local files (CSV, JSON)
        local_responses = await self._load_local_ema_data(request)
        responses.extend(local_responses)
        
        # Fetch from REDCap if configured
        if request.source in [None, EMASourceType.REDCAP]:
            redcap_responses = await self._fetch_redcap_data(request)
            responses.extend(redcap_responses)
        
        # Fetch from mobile app API
        if request.source in [None, EMASourceType.MOBILE_APP]:
            mobile_responses = await self._fetch_mobile_app_data(request)
            responses.extend(mobile_responses)
        
        # Sort by timestamp
        responses.sort(key=lambda x: x.timestamp)
        return responses
    
    async def _load_local_ema_data(self, request: EMADataRequest) -> List[EMAResponse]:
        """Load EMA data from local files."""
        responses = []
        ema_file = self.data_dir / f"ema_data_{request.participant_id}.csv"
        
        if ema_file.exists():
            df = pd.read_csv(ema_file)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Filter by date range
            mask = (df['timestamp'] >= request.start_date) & (df['timestamp'] <= request.end_date)
            filtered_df = df[mask]
            
            for _, row in filtered_df.iterrows():
                response = EMAResponse(
                    participant_id=request.participant_id,
                    response_id=str(row.get('response_id', f"local_{row.name}")),
                    timestamp=row['timestamp'],
                    response_type=EMAResponseType(row['response_type']),
                    value=row['value'],
                    scale_min=row.get('scale_min'),
                    scale_max=row.get('scale_max'),
                    source=EMASourceType.MOBILE_APP,
                    metadata=json.loads(row.get('metadata', '{}'))
                )
                responses.append(response)
        
        return responses
    
    async def _fetch_redcap_data(self, request: EMADataRequest) -> List[EMAResponse]:
        """Fetch EMA data from REDCap API."""
        # Placeholder for REDCap integration
        # In a real implementation, this would use the REDCap API
        logger.info("REDCap integration placeholder - implement with actual API credentials")
        return []
    
    async def _fetch_mobile_app_data(self, request: EMADataRequest) -> List[EMAResponse]:
        """Fetch EMA data from mobile app API."""
        # Placeholder for mobile app API integration
        logger.info("Mobile app API integration placeholder")
        return []
    
    def _validate_responses(self, responses: List[EMAResponse]) -> List[EMAResponse]:
        """Validate and filter EMA responses."""
        valid_responses = []
        
        for response in responses:
            try:
                if response.response_type in self.response_validators:
                    if self.response_validators[response.response_type](response):
                        valid_responses.append(response)
                else:
                    # Default validation
                    if self._validate_default_response(response):
                        valid_responses.append(response)
            except Exception as e:
                logger.warning(f"Validation failed for response {response.response_id}: {e}")
                continue
        
        logger.info(f"Validated {len(valid_responses)}/{len(responses)} responses")
        return valid_responses
    
    def _validate_mood_response(self, response: EMAResponse) -> bool:
        """Validate mood scale responses."""
        if isinstance(response.value, (int, float)):
            return 0 <= response.value <= 10
        return False
    
    def _validate_symptom_response(self, response: EMAResponse) -> bool:
        """Validate symptom rating responses."""
        if isinstance(response.value, (int, float)):
            return 0 <= response.value <= 5
        elif isinstance(response.value, str):
            return response.value.lower() in ['none', 'mild', 'moderate', 'severe']
        return False
    
    def _validate_sleep_response(self, response: EMAResponse) -> bool:
        """Validate sleep quality responses."""
        if isinstance(response.value, (int, float)):
            return 0 <= response.value <= 10
        return False
    
    def _validate_default_response(self, response: EMAResponse) -> bool:
        """Default response validation."""
        return response.value is not None
    
    def _calculate_data_quality(self, responses: List[EMAResponse], request: EMADataRequest) -> float:
        """Calculate data quality score based on completeness and consistency."""
        if not responses:
            return 0.0
        
        total_days = (request.end_date - request.start_date).days + 1
        response_days = len(set(r.timestamp.date() for r in responses))
        
        # Completeness score (0-1)
        completeness = min(response_days / total_days, 1.0)
        
        # Consistency score based on regular intervals
        timestamps = sorted([r.timestamp for r in responses])
        intervals = [(timestamps[i+1] - timestamps[i]).total_seconds() 
                    for i in range(len(timestamps)-1)]
        
        if intervals:
            mean_interval = np.mean(intervals)
            std_interval = np.std(intervals)
            consistency = max(0, 1 - (std_interval / mean_interval if mean_interval > 0 else 1))
        else:
            consistency = 1.0
        
        # Overall quality score
        quality_score = (completeness * 0.6) + (consistency * 0.4)
        return min(max(quality_score, 0.0), 1.0)
    
    def _analyze_mood_trends(self, responses: List[EMAResponse]) -> Dict[str, float]:
        """Analyze mood trends from EMA responses."""
        mood_responses = [r for r in responses if r.response_type == EMAResponseType.MOOD_SCALE]
        
        if not mood_responses:
            return {}
        
        # Convert to normalized values
        mood_values = [r.normalize_value() for r in mood_responses]
        timestamps = [r.timestamp for r in mood_responses]
        
        # Create time series
        df = pd.DataFrame({
            'timestamp': timestamps,
            'mood': mood_values
        })
        df.set_index('timestamp', inplace=True)
        
        # Calculate trends
        trends = {
            'current_mood': float(mood_values[-1]) if mood_values else 0.0,
            'average_mood': float(np.mean(mood_values)),
            'mood_variability': float(np.std(mood_values)),
            'trend_slope': self._calculate_trend_slope(df['mood']),
            'morning_avg': self._calculate_time_of_day_avg(df, 6, 12),
            'afternoon_avg': self._calculate_time_of_day_avg(df, 12, 18),
            'evening_avg': self._calculate_time_of_day_avg(df, 18, 24),
        }
        
        return trends
    
    def _calculate_trend_slope(self, mood_series: pd.Series) -> float:
        """Calculate the slope of mood trend over time."""
        if len(mood_series) < 2:
            return 0.0
        
        x = np.arange(len(mood_series))
        y = mood_series.values
        slope = np.polyfit(x, y, 1)[0]
        return float(slope)
    
    def _calculate_time_of_day_avg(self, df: pd.DataFrame, start_hour: int, end_hour: int) -> float:
        """Calculate average mood for specific time of day."""
        time_mask = (df.index.hour >= start_hour) & (df.index.hour < end_hour)
        time_data = df[time_mask]['mood']
        return float(time_data.mean()) if not time_data.empty else 0.0
    
    def _generate_scheduling_recommendations(self, 
                                           responses: List[EMAResponse],
                                           mood_trends: Dict[str, float]) -> Dict[str, Any]:
        """Generate TMS scheduling recommendations based on EMA data."""
        recommendations = {}
        
        # Optimal time of day based on mood patterns
        if mood_trends.get('morning_avg', 0) > mood_trends.get('afternoon_avg', 0):
            recommendations['optimal_time'] = 'morning'
            recommendations['suggested_hours'] = [9, 10, 11]
        else:
            recommendations['optimal_time'] = 'afternoon'
            recommendations['suggested_hours'] = [13, 14, 15]
        
        # Frequency recommendations based on mood stability
        mood_variability = mood_trends.get('mood_variability', 0)
        if mood_variability > 0.3:
            recommendations['frequency'] = 'high'  # Daily sessions
            recommendations['sessions_per_week'] = 5
        elif mood_variability > 0.2:
            recommendations['frequency'] = 'moderate'  # 3x per week
            recommendations['sessions_per_week'] = 3
        else:
            recommendations['frequency'] = 'low'  # 2x per week
            recommendations['sessions_per_week'] = 2
        
        # Urgency based on current mood and trend
        current_mood = mood_trends.get('current_mood', 0.5)
        trend_slope = mood_trends.get('trend_slope', 0)
        
        if current_mood < 0.3 and trend_slope < 0:
            recommendations['urgency'] = 'high'
            recommendations['schedule_within_days'] = 1
        elif current_mood < 0.5:
            recommendations['urgency'] = 'moderate'
            recommendations['schedule_within_days'] = 3
        else:
            recommendations['urgency'] = 'low'
            recommendations['schedule_within_days'] = 7
        
        return recommendations
    
    def _create_response_summary(self, responses: List[EMAResponse]) -> Dict[str, Any]:
        """Create summary statistics for EMA responses."""
        if not responses:
            return {}
        
        summary = {}
        
        # Group by response type
        by_type = {}
        for response in responses:
            if response.response_type not in by_type:
                by_type[response.response_type] = []
            by_type[response.response_type].append(response)
        
        # Calculate statistics for each type
        for response_type, type_responses in by_type.items():
            normalized_values = [r.normalize_value() for r in type_responses]
            summary[response_type.value] = {
                'count': len(type_responses),
                'mean': float(np.mean(normalized_values)),
                'std': float(np.std(normalized_values)),
                'min': float(np.min(normalized_values)),
                'max': float(np.max(normalized_values)),
                'latest': float(normalized_values[-1])
            }
        
        return summary


# Utility functions for EMA data processing
async def validate_ema_file(file_path: Path) -> Dict[str, Any]:
    """Validate EMA data file format and content."""
    validation_result = {
        'valid': False,
        'errors': [],
        'warnings': [],
        'record_count': 0,
        'date_range': None
    }
    
    try:
        if not file_path.exists():
            validation_result['errors'].append(f"File does not exist: {file_path}")
            return validation_result
        
        if file_path.suffix.lower() == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix.lower() == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        else:
            validation_result['errors'].append(f"Unsupported file format: {file_path.suffix}")
            return validation_result
        
        # Check required columns
        required_columns = ['participant_id', 'timestamp', 'response_type', 'value']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            validation_result['errors'].extend([
                f"Missing required column: {col}" for col in missing_columns
            ])
            return validation_result
        
        # Validate data types and values
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        validation_result['record_count'] = len(df)
        validation_result['date_range'] = {
            'start': df['timestamp'].min(),
            'end': df['timestamp'].max()
        }
        
        # Check for valid response types
        valid_types = [t.value for t in EMAResponseType]
        invalid_types = df[~df['response_type'].isin(valid_types)]['response_type'].unique()
        
        if len(invalid_types) > 0:
            validation_result['warnings'].extend([
                f"Unknown response type: {t}" for t in invalid_types
            ])
        
        validation_result['valid'] = len(validation_result['errors']) == 0
        
    except Exception as e:
        validation_result['errors'].append(f"File validation error: {str(e)}")
    
    return validation_result


def create_sample_ema_data(participant_id: str, days: int = 14) -> pd.DataFrame:
    """Create sample EMA data for testing purposes."""
    np.random.seed(42)  # For reproducible results
    
    records = []
    start_date = datetime.now() - timedelta(days=days)
    
    for day in range(days):
        current_date = start_date + timedelta(days=day)
        
        # Generate 2-4 responses per day
        daily_responses = np.random.randint(2, 5)
        
        for response_num in range(daily_responses):
            # Random time during the day
            hour = np.random.randint(8, 22)
            minute = np.random.randint(0, 60)
            timestamp = current_date.replace(hour=hour, minute=minute)
            
            # Random response type
            response_type = np.random.choice(list(EMAResponseType))
            
            # Generate realistic values based on type
            if response_type == EMAResponseType.MOOD_SCALE:
                value = max(1, min(10, np.random.normal(6, 2)))
                scale_min, scale_max = 1, 10
            elif response_type == EMAResponseType.SLEEP_QUALITY:
                value = max(1, min(10, np.random.normal(7, 1.5)))
                scale_min, scale_max = 1, 10
            else:
                value = max(0, min(5, np.random.normal(2.5, 1)))
                scale_min, scale_max = 0, 5
            
            records.append({
                'participant_id': participant_id,
                'response_id': f"sample_{day}_{response_num}",
                'timestamp': timestamp,
                'response_type': response_type.value,
                'value': round(value, 1),
                'scale_min': scale_min,
                'scale_max': scale_max,
                'metadata': json.dumps({'source': 'sample_generator', 'day': day})
            })
    
    return pd.DataFrame(records)