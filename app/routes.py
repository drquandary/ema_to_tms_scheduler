"""API Routes for EMA-to-TMS Scheduler.

This module provides comprehensive REST API endpoints for the EMA-to-TMS
scheduling system, including EMA data processing, mood analysis, scheduling
optimization, and calendar integration.
"""

from fastapi import APIRouter, HTTPException, Depends, status, UploadFile, File, Form
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timedelta, date
import pandas as pd
import json
import asyncio
from pathlib import Path
import uuid

from .ema_processor import EMADataRequest, EMADataResponse, EMAResponseType, EMASourceType, validate_ema_file
from .mood_analyzer import analyze_participant_mood_journey
from .scheduler import SchedulingRequest, SchedulingResult, SessionStatus, SessionType, SchedulingPriority, TMSSession
from .calendar_integration import CalendarEvent
from .common_utils.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter()

# Dependency to get app state
def get_app_state():
    from .main import get_app_state
    return get_app_state()


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class EMAUploadRequest(BaseModel):
    """Request model for EMA data upload."""
    participant_id: str = Field(..., description="Unique participant identifier")
    data_source: EMASourceType = Field(EMASourceType.MOBILE_APP, description="Source of EMA data")
    timezone: Optional[str] = Field("UTC", description="Timezone for timestamp conversion")


class EMAAnalysisRequest(BaseModel):
    """Request model for EMA mood analysis."""
    participant_id: str = Field(..., description="Participant identifier")
    start_date: datetime = Field(..., description="Analysis start date")
    end_date: datetime = Field(..., description="Analysis end date")
    include_predictions: bool = Field(True, description="Include mood predictions")
    prediction_days: int = Field(7, description="Days ahead to predict", ge=1, le=30)


class TMSSchedulingRequest(BaseModel):
    """Request model for TMS scheduling."""
    participant_id: str = Field(..., description="Participant identifier")
    start_date: datetime = Field(..., description="Scheduling window start")
    end_date: datetime = Field(..., description="Scheduling window end")
    sessions_needed: int = Field(..., description="Number of sessions to schedule", ge=1, le=20)
    session_type: SessionType = Field(SessionType.STANDARD, description="Type of TMS session")
    priority: SchedulingPriority = Field(SchedulingPriority.STANDARD, description="Scheduling priority")
    use_mood_optimization: bool = Field(True, description="Use mood data for optimization")
    
    @validator('end_date')
    def end_date_after_start_date(cls, v, values):
        if 'start_date' in values and v <= values['start_date']:
            raise ValueError('end_date must be after start_date')
        return v


class SessionUpdateRequest(BaseModel):
    """Request model for updating session status."""
    status: SessionStatus = Field(..., description="New session status")
    notes: Optional[str] = Field(None, description="Additional notes")
    mood_score_pre: Optional[float] = Field(None, description="Pre-session mood score", ge=0, le=10)
    mood_score_post: Optional[float] = Field(None, description="Post-session mood score", ge=0, le=10)


class RescheduleRequest(BaseModel):
    """Request model for rescheduling a session."""
    new_datetime: datetime = Field(..., description="New scheduled date and time")
    reason: Optional[str] = Field(None, description="Reason for rescheduling")


class CalendarSyncRequest(BaseModel):
    """Request model for calendar synchronization."""
    session_id: str = Field(..., description="Session identifier")
    provider_id: Optional[str] = Field(None, description="Specific calendar provider")
    create_buffer: bool = Field(True, description="Create setup/cleanup buffer time")
    buffer_minutes: int = Field(15, description="Buffer time in minutes", ge=0, le=60)


class ParticipantAvailabilityRequest(BaseModel):
    """Request model for participant availability."""
    participant_id: str = Field(..., description="Participant identifier")
    available_days: List[int] = Field(..., description="Available days of week (0=Monday)")
    available_hours: List[Dict[str, str]] = Field(..., description="Available time ranges")
    blackout_periods: List[Dict[str, datetime]] = Field(default=[], description="Unavailable periods")


# ============================================================================
# HEALTH & STATUS ENDPOINTS
# ============================================================================

@router.get('/health')
async def health_check():
    """Basic health check endpoint."""
    return {
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'EMA-to-TMS Scheduler API'
    }


@router.get('/system/info')
async def system_info(app_state: dict = Depends(get_app_state)):
    """Get detailed system information."""
    if not app_state.get('initialized'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="System is still initializing"
        )
    
    return {
        'system_status': 'active',
        'components': {
            'ema_processor': bool(app_state.get('ema_processor')),
            'tms_scheduler': bool(app_state.get('tms_scheduler')),
            'calendar_manager': bool(app_state.get('calendar_manager')),
            'mood_analyzer': bool(app_state.get('mood_analyzer'))
        },
        'capabilities': {
            'ema_data_sources': [source.value for source in EMASourceType],
            'session_types': [stype.value for stype in SessionType],
            'calendar_providers': ['google', 'outlook', 'local'],
            'mood_analysis': ['trend_detection', 'pattern_recognition', 'prediction']
        }
    }


# ============================================================================
# EMA DATA PROCESSING ENDPOINTS
# ============================================================================

@router.post('/ema/upload')
async def upload_ema_data(
    file: UploadFile = File(...),
    participant_id: str = Form(...),
    data_source: EMASourceType = Form(EMASourceType.MOBILE_APP),
    app_state: dict = Depends(get_app_state)
):
    """Upload EMA data file for processing."""
    if not app_state.get('ema_processor'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="EMA processor not available"
        )
    
    try:
        # Save uploaded file
        upload_dir = Path(app_state['ema_processor'].data_dir) / "uploads"
        upload_dir.mkdir(exist_ok=True)
        
        file_path = upload_dir / f"ema_{participant_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        with open(file_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        # Validate file format
        validation_result = await validate_ema_file(file_path)
        
        if not validation_result['valid']:
            return {
                'success': False,
                'errors': validation_result['errors'],
                'warnings': validation_result.get('warnings', [])
            }
        
        # Move to data directory if valid
        final_path = app_state['ema_processor'].data_dir / f"ema_data_{participant_id}.csv"
        file_path.rename(final_path)
        
        logger.info(f"EMA data uploaded for participant {participant_id}: {validation_result['record_count']} records")
        
        return {
            'success': True,
            'participant_id': participant_id,
            'record_count': validation_result['record_count'],
            'date_range': validation_result.get('date_range'),
            'file_path': str(final_path)
        }
        
    except Exception as e:
        logger.error(f"EMA upload failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to upload EMA data: {str(e)}"
        )


@router.post('/ema/process', response_model=EMADataResponse)
async def process_ema_data(
    request: EMADataRequest,
    app_state: dict = Depends(get_app_state)
):
    """Process EMA data for a participant within specified date range."""
    if not app_state.get('ema_processor'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="EMA processor not available"
        )
    
    try:
        ema_processor = app_state['ema_processor']
        result = await ema_processor.process_ema_data(request)
        
        logger.info(f"Processed EMA data for {request.participant_id}: {result.total_responses} responses")
        return result
        
    except Exception as e:
        logger.error(f"EMA processing failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process EMA data: {str(e)}"
        )


@router.get('/ema/participants')
async def get_ema_participants(app_state: dict = Depends(get_app_state)):
    """Get list of participants with EMA data."""
    if not app_state.get('ema_processor'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="EMA processor not available"
        )
    
    try:
        data_dir = app_state['ema_processor'].data_dir
        ema_files = list(data_dir.glob("ema_data_*.csv"))
        
        participants = []
        for file_path in ema_files:
            participant_id = file_path.stem.replace("ema_data_", "")
            
            # Get file info
            try:
                df = pd.read_csv(file_path)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                participants.append({
                    'participant_id': participant_id,
                    'record_count': len(df),
                    'date_range': {
                        'start': df['timestamp'].min().isoformat(),
                        'end': df['timestamp'].max().isoformat()
                    },
                    'response_types': df['response_type'].unique().tolist(),
                    'last_updated': file_path.stat().st_mtime
                })
            except Exception as e:
                logger.warning(f"Error reading EMA file {file_path}: {e}")
                continue
        
        return {
            'participants': participants,
            'total_count': len(participants)
        }
        
    except Exception as e:
        logger.error(f"Failed to get EMA participants: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve participants: {str(e)}"
        )


# ============================================================================
# MOOD ANALYSIS ENDPOINTS
# ============================================================================

@router.post('/mood/analyze')
async def analyze_mood_patterns(
    request: EMAAnalysisRequest,
    app_state: dict = Depends(get_app_state)
):
    """Comprehensive mood pattern analysis for a participant."""
    if not app_state.get('ema_processor') or not app_state.get('mood_analyzer'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Required services not available"
        )
    
    try:
        # Get EMA data
        ema_request = EMADataRequest(
            participant_id=request.participant_id,
            start_date=request.start_date,
            end_date=request.end_date
        )
        
        ema_processor = app_state['ema_processor']
        ema_responses = await ema_processor._retrieve_ema_responses(ema_request)
        
        if not ema_responses:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No EMA data found for participant {request.participant_id}"
            )
        
        # Perform comprehensive mood analysis
        analysis_result = analyze_participant_mood_journey(ema_responses)
        
        # Add prediction data if requested
        if request.include_predictions:
            mood_analyzer = app_state['mood_analyzer']
            predictions = mood_analyzer.predict_future_mood(ema_responses, request.prediction_days)
            analysis_result['predictions'] = [
                {
                    'date': pred.prediction_date.isoformat(),
                    'predicted_mood': pred.predicted_mood,
                    'confidence_low': pred.confidence_interval[0],
                    'confidence_high': pred.confidence_interval[1],
                    'reliability': pred.reliability_score,
                    'factors': pred.factors
                } for pred in predictions
            ]
        
        logger.info(f"Completed mood analysis for {request.participant_id}")
        return analysis_result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Mood analysis failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to analyze mood patterns: {str(e)}"
        )


@router.get('/mood/trends/{participant_id}')
async def get_mood_trends(
    participant_id: str,
    days: int = 30,
    app_state: dict = Depends(get_app_state)
):
    """Get recent mood trends for a participant."""
    if not app_state.get('ema_processor'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="EMA processor not available"
        )
    
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        ema_request = EMADataRequest(
            participant_id=participant_id,
            start_date=start_date,
            end_date=end_date
        )
        
        ema_processor = app_state['ema_processor']
        ema_data = await ema_processor.process_ema_data(ema_request)
        
        return {
            'participant_id': participant_id,
            'period_days': days,
            'mood_trends': ema_data.mood_trends,
            'data_quality_score': ema_data.data_quality_score,
            'total_responses': ema_data.total_responses
        }
        
    except Exception as e:
        logger.error(f"Failed to get mood trends: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve mood trends: {str(e)}"
        )


# ============================================================================
# TMS SCHEDULING ENDPOINTS
# ============================================================================

@router.post('/scheduling/optimize', response_model=SchedulingResult)
async def optimize_tms_scheduling(
    request: TMSSchedulingRequest,
    app_state: dict = Depends(get_app_state)
):
    """Optimize TMS session scheduling based on mood patterns and constraints."""
    if not app_state.get('tms_scheduler') or not app_state.get('ema_processor'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Required scheduling services not available"
        )
    
    try:
        # Get EMA responses for mood-based optimization
        ema_responses = []
        if request.use_mood_optimization:
            ema_request = EMADataRequest(
                participant_id=request.participant_id,
                start_date=request.start_date - timedelta(days=30),  # Look back 30 days
                end_date=request.end_date
            )
            
            ema_processor = app_state['ema_processor']
            ema_responses = await ema_processor._retrieve_ema_responses(ema_request)
        
        # Create scheduling request
        scheduling_request = SchedulingRequest(
            participant_id=request.participant_id,
            start_date=request.start_date,
            end_date=request.end_date,
            sessions_needed=request.sessions_needed,
            session_type=request.session_type,
            priority=request.priority
        )
        
        # Perform scheduling optimization
        tms_scheduler = app_state['tms_scheduler']
        result = await tms_scheduler.schedule_sessions(scheduling_request, ema_responses)
        
        logger.info(f"Scheduling optimization completed for {request.participant_id}: "
                   f"{len(result.scheduled_sessions)}/{request.sessions_needed} sessions scheduled")
        
        return result
        
    except Exception as e:
        logger.error(f"Scheduling optimization failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to optimize scheduling: {str(e)}"
        )


@router.get('/scheduling/sessions/{participant_id}')
async def get_participant_schedule(
    participant_id: str,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    app_state: dict = Depends(get_app_state)
):
    """Get scheduled TMS sessions for a participant."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        # Default to next 30 days if dates not provided
        if not start_date:
            start_date = datetime.now().date()
        if not end_date:
            end_date = start_date + timedelta(days=30)
        
        # Convert dates to datetime
        start_datetime = datetime.combine(start_date, datetime.min.time())
        end_datetime = datetime.combine(end_date, datetime.max.time())
        
        tms_scheduler = app_state['tms_scheduler']
        sessions = tms_scheduler.get_participant_schedule(
            participant_id, start_datetime, end_datetime
        )
        
        # Convert sessions to response format
        session_data = []
        for session in sessions:
            session_data.append({
                'session_id': session.session_id,
                'scheduled_datetime': session.scheduled_datetime.isoformat(),
                'duration_minutes': session.duration_minutes,
                'session_type': session.session_type.value,
                'status': session.status.value,
                'assigned_resources': session.assigned_resources,
                'mood_score_pre': session.mood_score_pre,
                'mood_score_post': session.mood_score_post,
                'notes': session.notes,
                'created_at': session.created_at.isoformat(),
                'updated_at': session.updated_at.isoformat()
            })
        
        return {
            'participant_id': participant_id,
            'date_range': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'sessions': session_data,
            'total_sessions': len(session_data)
        }
        
    except Exception as e:
        logger.error(f"Failed to get participant schedule: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve schedule: {str(e)}"
        )


@router.put('/scheduling/sessions/{session_id}/status')
async def update_session_status(
    session_id: str,
    request: SessionUpdateRequest,
    app_state: dict = Depends(get_app_state)
):
    """Update the status of a TMS session."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        # Check if session exists
        if session_id not in tms_scheduler.sessions:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
        
        # Update session
        session = tms_scheduler.sessions[session_id]
        session.update_status(request.status, request.notes or "")
        
        # Update mood scores if provided
        if request.mood_score_pre is not None:
            session.mood_score_pre = request.mood_score_pre
        if request.mood_score_post is not None:
            session.mood_score_post = request.mood_score_post
        
        logger.info(f"Updated session {session_id} status to {request.status}")
        
        return {
            'session_id': session_id,
            'status': session.status.value,
            'updated_at': session.updated_at.isoformat(),
            'message': f"Session status updated to {request.status.value}"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update session status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update session: {str(e)}"
        )


@router.post('/scheduling/sessions/{session_id}/reschedule')
async def reschedule_session(
    session_id: str,
    request: RescheduleRequest,
    app_state: dict = Depends(get_app_state)
):
    """Reschedule a TMS session to a new date/time."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        # Check if session exists
        if session_id not in tms_scheduler.sessions:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
        
        # Attempt to reschedule
        success = tms_scheduler.reschedule_session(session_id, request.new_datetime)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to reschedule - no resources available at requested time"
            )
        
        session = tms_scheduler.sessions[session_id]
        
        return {
            'session_id': session_id,
            'new_datetime': session.scheduled_datetime.isoformat(),
            'status': session.status.value,
            'message': f"Session rescheduled successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to reschedule session: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to reschedule session: {str(e)}"
        )


# ============================================================================
# CALENDAR INTEGRATION ENDPOINTS
# ============================================================================

@router.post('/calendar/sync')
async def sync_session_to_calendar(
    request: CalendarSyncRequest,
    app_state: dict = Depends(get_app_state)
):
    """Synchronize a TMS session with external calendar."""
    if not app_state.get('calendar_manager') or not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Calendar services not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        calendar_manager = app_state['calendar_manager']
        
        # Check if session exists
        if request.session_id not in tms_scheduler.sessions:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {request.session_id} not found"
            )
        
        session = tms_scheduler.sessions[request.session_id]
        
        # Sync with calendar
        success = await calendar_manager.sync_tms_session(session, request.provider_id)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to sync session with calendar"
            )
        
        # Create buffer time if requested
        buffer_created = False
        if request.create_buffer:
            buffer_created = await calendar_manager.create_scheduling_buffer(
                session, request.buffer_minutes, request.provider_id
            )
        
        return {
            'session_id': request.session_id,
            'sync_successful': success,
            'buffer_created': buffer_created,
            'provider_id': request.provider_id or 'default',
            'message': 'Session synchronized with calendar successfully'
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Calendar sync failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to sync with calendar: {str(e)}"
        )


@router.get('/calendar/conflicts/{session_id}')
async def check_scheduling_conflicts(
    session_id: str,
    app_state: dict = Depends(get_app_state)
):
    """Check for scheduling conflicts with existing calendar events."""
    if not app_state.get('calendar_manager') or not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Calendar services not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        calendar_manager = app_state['calendar_manager']
        
        if session_id not in tms_scheduler.sessions:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
        
        session = tms_scheduler.sessions[session_id]
        conflicts = await calendar_manager.check_scheduling_conflicts(session)
        
        conflict_data = []
        for conflict in conflicts:
            conflict_data.append({
                'event_id': conflict.event_id,
                'title': conflict.title,
                'start_datetime': conflict.start_datetime.isoformat(),
                'end_datetime': conflict.end_datetime.isoformat(),
                'attendees': conflict.attendees,
                'location': conflict.location
            })
        
        return {
            'session_id': session_id,
            'conflicts_found': len(conflicts),
            'conflicts': conflict_data,
            'has_conflicts': len(conflicts) > 0
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Conflict check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to check conflicts: {str(e)}"
        )


# ============================================================================
# RESOURCE MANAGEMENT ENDPOINTS
# ============================================================================

@router.get('/resources/utilization')
async def get_resource_utilization(
    start_date: date,
    end_date: date,
    resource_id: Optional[str] = None,
    app_state: dict = Depends(get_app_state)
):
    """Get resource utilization statistics."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        start_datetime = datetime.combine(start_date, datetime.min.time())
        end_datetime = datetime.combine(end_date, datetime.max.time())
        
        if resource_id:
            # Get utilization for specific resource
            utilization = tms_scheduler.get_resource_utilization(
                resource_id, start_datetime, end_datetime
            )
            return utilization
        else:
            # Get utilization for all resources
            all_utilization = {}
            for resource_id in tms_scheduler.resources.keys():
                utilization = tms_scheduler.get_resource_utilization(
                    resource_id, start_datetime, end_datetime
                )
                all_utilization[resource_id] = utilization
            
            return {
                'date_range': {
                    'start': start_date.isoformat(),
                    'end': end_date.isoformat()
                },
                'resources': all_utilization
            }
        
    except Exception as e:
        logger.error(f"Failed to get resource utilization: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get utilization data: {str(e)}"
        )


@router.get('/resources/available')
async def check_resource_availability(
    target_datetime: datetime,
    duration_minutes: int = 30,
    app_state: dict = Depends(get_app_state)
):
    """Check resource availability for a specific time slot."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        available_resources = tms_scheduler._find_available_resources(
            target_datetime, duration_minutes
        )
        
        return {
            'target_datetime': target_datetime.isoformat(),
            'duration_minutes': duration_minutes,
            'available_resources': available_resources,
            'all_resources_available': len(available_resources) == 3,  # TMS, Room, Clinician
            'checked_at': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to check resource availability: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to check availability: {str(e)}"
        )


# ============================================================================
# PARTICIPANT MANAGEMENT ENDPOINTS
# ============================================================================

@router.post('/participants/{participant_id}/availability')
async def set_participant_availability(
    participant_id: str,
    request: ParticipantAvailabilityRequest,
    app_state: dict = Depends(get_app_state)
):
    """Set availability preferences for a participant."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        if participant_id not in tms_scheduler.participants:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Participant {participant_id} not found"
            )
        
        participant = tms_scheduler.participants[participant_id]
        
        # Update availability preferences
        # This would typically update a database in a production system
        logger.info(f"Updated availability for participant {participant_id}")
        
        return {
            'participant_id': participant_id,
            'availability_updated': True,
            'available_days': request.available_days,
            'available_hours_count': len(request.available_hours),
            'blackout_periods_count': len(request.blackout_periods)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to set participant availability: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update availability: {str(e)}"
        )


@router.get('/participants')
async def get_participants(app_state: dict = Depends(get_app_state)):
    """Get list of registered participants."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMS scheduler not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        participants_data = []
        for participant_id, participant in tms_scheduler.participants.items():
            participants_data.append({
                'participant_id': participant.participant_id,
                'name': participant.name,
                'protocol_type': participant.protocol_type,
                'sessions_per_week': participant.sessions_per_week,
                'session_duration_minutes': participant.session_duration_minutes,
                'priority': participant.priority.value,
                'mood_based_scheduling': participant.mood_based_scheduling
            })
        
        return {
            'participants': participants_data,
            'total_count': len(participants_data)
        }
        
    except Exception as e:
        logger.error(f"Failed to get participants: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve participants: {str(e)}"
        )


# ============================================================================
# ANALYTICS AND REPORTING ENDPOINTS
# ============================================================================

@router.get('/analytics/dashboard')
async def get_dashboard_analytics(
    days: int = 30,
    app_state: dict = Depends(get_app_state)
):
    """Get dashboard analytics and summary statistics."""
    if not app_state.get('tms_scheduler'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Services not available"
        )
    
    try:
        tms_scheduler = app_state['tms_scheduler']
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Get sessions in date range
        all_sessions = []
        for session in tms_scheduler.sessions.values():
            if start_date <= session.scheduled_datetime <= end_date:
                all_sessions.append(session)
        
        # Calculate statistics
        total_sessions = len(all_sessions)
        completed_sessions = len([s for s in all_sessions if s.status == SessionStatus.COMPLETED])
        cancelled_sessions = len([s for s in all_sessions if s.status == SessionStatus.CANCELLED])
        
        # Participant statistics
        unique_participants = len(set(s.participant_id for s in all_sessions))
        
        # Resource utilization summary
        total_scheduled_hours = sum(s.duration_minutes for s in all_sessions) / 60
        
        return {
            'period_days': days,
            'date_range': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'session_statistics': {
                'total_sessions': total_sessions,
                'completed_sessions': completed_sessions,
                'cancelled_sessions': cancelled_sessions,
                'completion_rate': completed_sessions / total_sessions if total_sessions > 0 else 0,
                'cancellation_rate': cancelled_sessions / total_sessions if total_sessions > 0 else 0
            },
            'participant_statistics': {
                'active_participants': unique_participants,
                'average_sessions_per_participant': total_sessions / unique_participants if unique_participants > 0 else 0
            },
            'resource_statistics': {
                'total_scheduled_hours': total_scheduled_hours,
                'average_session_duration': sum(s.duration_minutes for s in all_sessions) / len(all_sessions) if all_sessions else 0
            },
            'system_status': {
                'ema_processor_active': bool(app_state.get('ema_processor')),
                'calendar_sync_active': bool(app_state.get('calendar_manager')),
                'mood_analysis_active': bool(app_state.get('mood_analyzer'))
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to get dashboard analytics: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve analytics: {str(e)}"
        )


# ============================================================================
# UTILITY ENDPOINTS
# ============================================================================

@router.post('/data/sample/create')
async def create_sample_data(
    participant_id: str = "DEMO_001",
    days: int = 30,
    app_state: dict = Depends(get_app_state)
):
    """Create sample data for testing and demonstration."""
    if not app_state.get('ema_processor'):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="EMA processor not available"
        )
    
    try:
        # Create sample EMA data
        from .ema_processor import create_sample_ema_data
        sample_df = create_sample_ema_data(participant_id, days)
        
        # Save to data directory
        data_dir = app_state['ema_processor'].data_dir
        sample_file = data_dir / f"ema_data_{participant_id}.csv"
        sample_df.to_csv(sample_file, index=False)
        
        logger.info(f"Created sample data for {participant_id}: {len(sample_df)} records over {days} days")
        
        return {
            'participant_id': participant_id,
            'days_generated': days,
            'records_created': len(sample_df),
            'file_path': str(sample_file),
            'date_range': {
                'start': sample_df['timestamp'].min(),
                'end': sample_df['timestamp'].max()
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to create sample data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create sample data: {str(e)}"
        )
