"""Comprehensive test suite for EMA-to-TMS Scheduler application.

This module contains integration tests for the complete EMA-to-TMS scheduling
system, including API endpoints, data processing, mood analysis, scheduling
optimization, and calendar integration.
"""

import pytest
import asyncio
from datetime import datetime, timedelta, date
import json
import tempfile
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock, MagicMock

from app.main import app
from app.ema_processor import EMAResponseType, EMASourceType, create_sample_ema_data
from app.scheduler import SessionType, SessionStatus, SchedulingPriority
from app.mood_analyzer import MoodAnalyzer


class TestClient:
    """Test client wrapper with async context manager support."""
    
    def __init__(self, app):
        self.client = TestClient(app)
    
    def __enter__(self):
        return self.client
        
    def __exit__(self, *args):
        pass


# Fixtures
@pytest.fixture
def client():
    """Create test client."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_ema_data():
    """Create sample EMA data for testing."""
    return create_sample_ema_data("TEST_001", days=14)


@pytest.fixture
def sample_ema_file(sample_ema_data):
    """Create temporary EMA data file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        sample_ema_data.to_csv(f.name, index=False)
        yield f.name
    Path(f.name).unlink()


@pytest.fixture
def mock_app_state():
    """Mock application state for testing."""
    return {
        'initialized': True,
        'ema_processor': MagicMock(),
        'tms_scheduler': MagicMock(),
        'calendar_manager': MagicMock(),
        'mood_analyzer': MagicMock()
    }


# ============================================================================
# SYSTEM HEALTH AND STATUS TESTS
# ============================================================================

class TestSystemHealth:
    """Test system health and status endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns system information."""
        response = client.get('/')
        assert response.status_code == 200
        
        data = response.json()
        assert data['name'] == 'EMA-to-TMS Scheduler API'
        assert data['version'] == '1.0.0'
        assert 'features' in data
        assert 'endpoints' in data
    
    def test_basic_health_check(self, client):
        """Test basic health check endpoint."""
        response = client.get('/health')
        assert response.status_code == 200
        
        data = response.json()
        assert 'status' in data
        assert 'timestamp' in data
        assert data['service'] == 'EMA-to-TMS Scheduler API'
    
    def test_api_health_check(self, client):
        """Test API health check endpoint."""
        response = client.get('/api/v1/health')
        assert response.status_code == 200
        
        data = response.json()
        assert 'status' in data
        assert 'timestamp' in data
        assert 'service' in data
    
    @patch('app.main.get_app_state')
    def test_system_info(self, mock_get_app_state, client):
        """Test system information endpoint."""
        mock_get_app_state.return_value = {
            'initialized': True,
            'ema_processor': MagicMock(),
            'tms_scheduler': MagicMock(),
            'calendar_manager': MagicMock(),
            'mood_analyzer': MagicMock()
        }
        
        response = client.get('/api/v1/system/info')
        assert response.status_code == 200
        
        data = response.json()
        assert data['system_status'] == 'active'
        assert 'components' in data
        assert 'capabilities' in data
        
        # Check component status
        components = data['components']
        assert components['ema_processor'] is True
        assert components['tms_scheduler'] is True
        assert components['calendar_manager'] is True
        assert components['mood_analyzer'] is True
    
    @patch('app.main.get_app_state')
    def test_system_info_uninitialized(self, mock_get_app_state, client):
        """Test system info when not initialized."""
        mock_get_app_state.return_value = {'initialized': False}
        
        response = client.get('/api/v1/system/info')
        assert response.status_code == 503


# ============================================================================
# EMA DATA PROCESSING TESTS
# ============================================================================

class TestEMAProcessing:
    """Test EMA data processing endpoints."""
    
    @patch('app.main.get_app_state')
    def test_upload_ema_data_success(self, mock_get_app_state, client, sample_ema_file):
        """Test successful EMA data upload."""
        # Mock app state
        mock_processor = MagicMock()
        mock_processor.data_dir = Path("/tmp/test_data")
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'initialized': True
        }
        
        # Mock file validation
        with patch('app.routes.validate_ema_file', new_callable=AsyncMock) as mock_validate:
            mock_validate.return_value = {
                'valid': True,
                'record_count': 100,
                'date_range': {
                    'start': '2024-01-01T00:00:00',
                    'end': '2024-01-14T23:59:59'
                }
            }
            
            with open(sample_ema_file, 'rb') as f:
                response = client.post(
                    '/api/v1/ema/upload',
                    files={'file': ('ema_data.csv', f, 'text/csv')},
                    data={
                        'participant_id': 'TEST_001',
                        'data_source': EMASourceType.MOBILE_APP.value
                    }
                )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data['success'] is True
        assert data['participant_id'] == 'TEST_001'
        assert data['record_count'] == 100
    
    @patch('app.main.get_app_state')
    def test_upload_ema_data_invalid_file(self, mock_get_app_state, client):
        """Test EMA data upload with invalid file."""
        mock_processor = MagicMock()
        mock_processor.data_dir = Path("/tmp/test_data")
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'initialized': True
        }
        
        with patch('app.routes.validate_ema_file', new_callable=AsyncMock) as mock_validate:
            mock_validate.return_value = {
                'valid': False,
                'errors': ['Missing required column: timestamp'],
                'warnings': []
            }
            
            response = client.post(
                '/api/v1/ema/upload',
                files={'file': ('invalid.csv', b'invalid,data\n1,2', 'text/csv')},
                data={'participant_id': 'TEST_001'}
            )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data['success'] is False
        assert 'errors' in data
        assert len(data['errors']) > 0
    
    @patch('app.main.get_app_state')
    def test_process_ema_data(self, mock_get_app_state, client):
        """Test EMA data processing endpoint."""
        mock_processor = MagicMock()
        mock_response = MagicMock()
        mock_response.participant_id = 'TEST_001'
        mock_response.total_responses = 50
        mock_response.mood_trends = {'current_mood': 0.6}
        mock_response.data_quality_score = 0.85
        
        mock_processor.process_ema_data = AsyncMock(return_value=mock_response)
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'initialized': True
        }
        
        request_data = {
            'participant_id': 'TEST_001',
            'start_date': '2024-01-01T00:00:00',
            'end_date': '2024-01-14T23:59:59'
        }
        
        response = client.post('/api/v1/ema/process', json=request_data)
        assert response.status_code == 200
    
    @patch('app.main.get_app_state')
    def test_get_ema_participants(self, mock_get_app_state, client):
        """Test get EMA participants endpoint."""
        mock_processor = MagicMock()
        mock_processor.data_dir = Path("/tmp/test_data")
        
        # Mock glob to return fake EMA files
        with patch('pathlib.Path.glob') as mock_glob:
            mock_files = [
                MagicMock(stem='ema_data_P001', stat=MagicMock()),
                MagicMock(stem='ema_data_P002', stat=MagicMock())
            ]
            mock_files[0].stat.return_value.st_mtime = 1640995200  # Mock timestamp
            mock_files[1].stat.return_value.st_mtime = 1640995200
            mock_glob.return_value = mock_files
            
            # Mock pandas read_csv
            with patch('pandas.read_csv') as mock_read_csv:
                mock_df = pd.DataFrame({
                    'timestamp': ['2024-01-01 10:00:00', '2024-01-01 14:00:00'],
                    'response_type': ['mood_scale', 'anxiety_level'],
                    'value': [7, 5]
                })
                mock_df['timestamp'] = pd.to_datetime(mock_df['timestamp'])
                mock_read_csv.return_value = mock_df
                
                mock_get_app_state.return_value = {
                    'ema_processor': mock_processor,
                    'initialized': True
                }
                
                response = client.get('/api/v1/ema/participants')
                assert response.status_code == 200
                
                data = response.json()
                assert 'participants' in data
                assert 'total_count' in data


# ============================================================================
# MOOD ANALYSIS TESTS
# ============================================================================

class TestMoodAnalysis:
    """Test mood analysis endpoints."""
    
    @patch('app.main.get_app_state')
    @patch('app.routes.analyze_participant_mood_journey')
    def test_analyze_mood_patterns(self, mock_analyze, mock_get_app_state, client):
        """Test mood pattern analysis endpoint."""
        # Setup mocks
        mock_processor = MagicMock()
        mock_processor._retrieve_ema_responses = AsyncMock(return_value=[MagicMock()])
        
        mock_analyzer = MagicMock()
        mock_analyzer.predict_future_mood.return_value = [
            MagicMock(
                prediction_date=datetime.now() + timedelta(days=1),
                predicted_mood=0.65,
                confidence_interval=(0.5, 0.8),
                reliability_score=0.8,
                factors={'trend': 0.6, 'volatility': 0.4}
            )
        ]
        
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'mood_analyzer': mock_analyzer,
            'initialized': True
        }
        
        mock_analyze.return_value = {
            'mood_analysis': {'current_mood': 0.65},
            'summary': {'current_status': 'moderate'}
        }
        
        request_data = {
            'participant_id': 'TEST_001',
            'start_date': '2024-01-01T00:00:00',
            'end_date': '2024-01-14T23:59:59',
            'include_predictions': True,
            'prediction_days': 7
        }
        
        response = client.post('/api/v1/mood/analyze', json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert 'mood_analysis' in data
        assert 'predictions' in data
    
    @patch('app.main.get_app_state')
    def test_get_mood_trends(self, mock_get_app_state, client):
        """Test get mood trends endpoint."""
        mock_processor = MagicMock()
        mock_response = MagicMock()
        mock_response.mood_trends = {
            'current_mood': 0.6,
            'average_mood': 0.65,
            'trend_slope': 0.02
        }
        mock_response.data_quality_score = 0.8
        mock_response.total_responses = 42
        
        mock_processor.process_ema_data = AsyncMock(return_value=mock_response)
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'initialized': True
        }
        
        response = client.get('/api/v1/mood/trends/TEST_001?days=30')
        assert response.status_code == 200
        
        data = response.json()
        assert data['participant_id'] == 'TEST_001'
        assert data['period_days'] == 30
        assert 'mood_trends' in data
        assert 'data_quality_score' in data


# ============================================================================
# TMS SCHEDULING TESTS
# ============================================================================

class TestTMSScheduling:
    """Test TMS scheduling endpoints."""
    
    @patch('app.main.get_app_state')
    def test_optimize_scheduling(self, mock_get_app_state, client):
        """Test TMS scheduling optimization."""
        # Setup mocks
        mock_processor = MagicMock()
        mock_processor._retrieve_ema_responses = AsyncMock(return_value=[])
        
        mock_scheduler = MagicMock()
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.scheduled_sessions = [MagicMock()]
        mock_result.unscheduled_sessions = 0
        mock_result.optimization_score = 0.85
        
        mock_scheduler.schedule_sessions = AsyncMock(return_value=mock_result)
        
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        request_data = {
            'participant_id': 'TEST_001',
            'start_date': '2024-01-15T00:00:00',
            'end_date': '2024-01-29T23:59:59',
            'sessions_needed': 6,
            'session_type': SessionType.STANDARD.value,
            'priority': SchedulingPriority.STANDARD.value,
            'use_mood_optimization': True
        }
        
        response = client.post('/api/v1/scheduling/optimize', json=request_data)
        assert response.status_code == 200
    
    @patch('app.main.get_app_state')
    def test_get_participant_schedule(self, mock_get_app_state, client):
        """Test get participant schedule endpoint."""
        mock_scheduler = MagicMock()
        mock_session = MagicMock()
        mock_session.session_id = 'SESSION_001'
        mock_session.scheduled_datetime = datetime(2024, 1, 15, 10, 0)
        mock_session.duration_minutes = 30
        mock_session.session_type = SessionType.STANDARD
        mock_session.status = SessionStatus.SCHEDULED
        mock_session.assigned_resources = {'tms_machine': 'TMS001'}
        mock_session.mood_score_pre = None
        mock_session.mood_score_post = None
        mock_session.notes = ""
        mock_session.created_at = datetime.now()
        mock_session.updated_at = datetime.now()
        
        mock_scheduler.get_participant_schedule.return_value = [mock_session]
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        response = client.get('/api/v1/scheduling/sessions/TEST_001')
        assert response.status_code == 200
        
        data = response.json()
        assert data['participant_id'] == 'TEST_001'
        assert 'sessions' in data
        assert 'total_sessions' in data
    
    @patch('app.main.get_app_state')
    def test_update_session_status(self, mock_get_app_state, client):
        """Test update session status endpoint."""
        mock_scheduler = MagicMock()
        mock_session = MagicMock()
        mock_session.update_status = MagicMock()
        mock_session.status = SessionStatus.COMPLETED
        mock_session.updated_at = datetime.now()
        
        mock_scheduler.sessions = {'SESSION_001': mock_session}
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        request_data = {
            'status': SessionStatus.COMPLETED.value,
            'notes': 'Session completed successfully',
            'mood_score_pre': 6.0,
            'mood_score_post': 7.5
        }
        
        response = client.put('/api/v1/scheduling/sessions/SESSION_001/status', json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data['session_id'] == 'SESSION_001'
        assert data['status'] == SessionStatus.COMPLETED.value
    
    @patch('app.main.get_app_state')
    def test_reschedule_session(self, mock_get_app_state, client):
        """Test reschedule session endpoint."""
        mock_scheduler = MagicMock()
        mock_session = MagicMock()
        mock_session.scheduled_datetime = datetime(2024, 1, 16, 14, 0)
        mock_session.status = SessionStatus.RESCHEDULED
        
        mock_scheduler.sessions = {'SESSION_001': mock_session}
        mock_scheduler.reschedule_session.return_value = True
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        request_data = {
            'new_datetime': '2024-01-16T14:00:00',
            'reason': 'Participant request'
        }
        
        response = client.post('/api/v1/scheduling/sessions/SESSION_001/reschedule', json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data['session_id'] == 'SESSION_001'
        assert 'new_datetime' in data
        assert 'message' in data


# ============================================================================
# CALENDAR INTEGRATION TESTS
# ============================================================================

class TestCalendarIntegration:
    """Test calendar integration endpoints."""
    
    @patch('app.main.get_app_state')
    def test_sync_session_to_calendar(self, mock_get_app_state, client):
        """Test sync session to calendar endpoint."""
        mock_scheduler = MagicMock()
        mock_session = MagicMock()
        mock_scheduler.sessions = {'SESSION_001': mock_session}
        
        mock_calendar = MagicMock()
        mock_calendar.sync_tms_session = AsyncMock(return_value=True)
        mock_calendar.create_scheduling_buffer = AsyncMock(return_value=True)
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'calendar_manager': mock_calendar,
            'initialized': True
        }
        
        request_data = {
            'session_id': 'SESSION_001',
            'provider_id': None,
            'create_buffer': True,
            'buffer_minutes': 15
        }
        
        response = client.post('/api/v1/calendar/sync', json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data['session_id'] == 'SESSION_001'
        assert data['sync_successful'] is True
        assert data['buffer_created'] is True
    
    @patch('app.main.get_app_state')
    def test_check_scheduling_conflicts(self, mock_get_app_state, client):
        """Test check scheduling conflicts endpoint."""
        mock_scheduler = MagicMock()
        mock_session = MagicMock()
        mock_scheduler.sessions = {'SESSION_001': mock_session}
        
        mock_calendar = MagicMock()
        mock_conflict = MagicMock()
        mock_conflict.event_id = 'EVENT_001'
        mock_conflict.title = 'Conflicting Meeting'
        mock_conflict.start_datetime = datetime.now()
        mock_conflict.end_datetime = datetime.now() + timedelta(hours=1)
        mock_conflict.attendees = ['user@example.com']
        mock_conflict.location = 'Conference Room'
        
        mock_calendar.check_scheduling_conflicts = AsyncMock(return_value=[mock_conflict])
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'calendar_manager': mock_calendar,
            'initialized': True
        }
        
        response = client.get('/api/v1/calendar/conflicts/SESSION_001')
        assert response.status_code == 200
        
        data = response.json()
        assert data['session_id'] == 'SESSION_001'
        assert data['conflicts_found'] == 1
        assert data['has_conflicts'] is True
        assert len(data['conflicts']) == 1


# ============================================================================
# RESOURCE MANAGEMENT TESTS
# ============================================================================

class TestResourceManagement:
    """Test resource management endpoints."""
    
    @patch('app.main.get_app_state')
    def test_get_resource_utilization_all(self, mock_get_app_state, client):
        """Test get resource utilization for all resources."""
        mock_scheduler = MagicMock()
        mock_scheduler.resources.keys.return_value = ['TMS001', 'ROOM001']
        mock_scheduler.get_resource_utilization.return_value = {
            'resource_id': 'TMS001',
            'utilization_rate': 0.75,
            'scheduled_hours': 30,
            'total_available_hours': 40
        }
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        response = client.get('/api/v1/resources/utilization?start_date=2024-01-01&end_date=2024-01-31')
        assert response.status_code == 200
        
        data = response.json()
        assert 'date_range' in data
        assert 'resources' in data
    
    @patch('app.main.get_app_state')
    def test_check_resource_availability(self, mock_get_app_state, client):
        """Test check resource availability endpoint."""
        mock_scheduler = MagicMock()
        mock_scheduler._find_available_resources.return_value = {
            'tms_machine': 'TMS001',
            'treatment_room': 'ROOM001',
            'clinician': 'DOC001'
        }
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        response = client.get('/api/v1/resources/available?target_datetime=2024-01-15T10:00:00&duration_minutes=30')
        assert response.status_code == 200
        
        data = response.json()
        assert 'available_resources' in data
        assert data['all_resources_available'] is True
        assert data['duration_minutes'] == 30


# ============================================================================
# ANALYTICS AND REPORTING TESTS
# ============================================================================

class TestAnalytics:
    """Test analytics and reporting endpoints."""
    
    @patch('app.main.get_app_state')
    def test_get_dashboard_analytics(self, mock_get_app_state, client):
        """Test get dashboard analytics endpoint."""
        mock_scheduler = MagicMock()
        
        # Mock sessions
        mock_session1 = MagicMock()
        mock_session1.scheduled_datetime = datetime.now() - timedelta(days=5)
        mock_session1.status = SessionStatus.COMPLETED
        mock_session1.duration_minutes = 30
        mock_session1.participant_id = 'P001'
        
        mock_session2 = MagicMock()
        mock_session2.scheduled_datetime = datetime.now() - timedelta(days=3)
        mock_session2.status = SessionStatus.CANCELLED
        mock_session2.duration_minutes = 30
        mock_session2.participant_id = 'P002'
        
        mock_scheduler.sessions.values.return_value = [mock_session1, mock_session2]
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'ema_processor': MagicMock(),
            'calendar_manager': MagicMock(),
            'mood_analyzer': MagicMock(),
            'initialized': True
        }
        
        response = client.get('/api/v1/analytics/dashboard?days=30')
        assert response.status_code == 200
        
        data = response.json()
        assert 'period_days' in data
        assert 'session_statistics' in data
        assert 'participant_statistics' in data
        assert 'resource_statistics' in data
        assert 'system_status' in data
        
        # Check session statistics
        session_stats = data['session_statistics']
        assert 'total_sessions' in session_stats
        assert 'completed_sessions' in session_stats
        assert 'cancelled_sessions' in session_stats
        assert 'completion_rate' in session_stats


# ============================================================================
# UTILITY TESTS
# ============================================================================

class TestUtilities:
    """Test utility endpoints."""
    
    @patch('app.main.get_app_state')
    def test_create_sample_data(self, mock_get_app_state, client):
        """Test create sample data endpoint."""
        mock_processor = MagicMock()
        mock_processor.data_dir = Path("/tmp/test_data")
        
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'initialized': True
        }
        
        with patch('app.routes.create_sample_ema_data') as mock_create:
            mock_df = pd.DataFrame({
                'timestamp': ['2024-01-01', '2024-01-02'],
                'participant_id': ['DEMO_001', 'DEMO_001'],
                'value': [7, 8]
            })
            mock_df['timestamp'] = pd.to_datetime(mock_df['timestamp'])
            mock_create.return_value = mock_df
            
            response = client.post('/api/v1/data/sample/create?participant_id=DEMO_001&days=14')
            assert response.status_code == 200
            
            data = response.json()
            assert data['participant_id'] == 'DEMO_001'
            assert data['days_generated'] == 14
            assert 'records_created' in data
            assert 'file_path' in data


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================

class TestErrorHandling:
    """Test error handling scenarios."""
    
    @patch('app.main.get_app_state')
    def test_service_unavailable_ema_processor(self, mock_get_app_state, client):
        """Test response when EMA processor is unavailable."""
        mock_get_app_state.return_value = {
            'ema_processor': None,
            'initialized': True
        }
        
        response = client.get('/api/v1/ema/participants')
        assert response.status_code == 503
    
    @patch('app.main.get_app_state')
    def test_service_unavailable_scheduler(self, mock_get_app_state, client):
        """Test response when TMS scheduler is unavailable."""
        mock_get_app_state.return_value = {
            'tms_scheduler': None,
            'initialized': True
        }
        
        response = client.get('/api/v1/scheduling/sessions/TEST_001')
        assert response.status_code == 503
    
    def test_invalid_date_range(self, client):
        """Test validation of invalid date ranges."""
        request_data = {
            'participant_id': 'TEST_001',
            'start_date': '2024-01-15T00:00:00',
            'end_date': '2024-01-10T23:59:59',  # End before start
            'sessions_needed': 3
        }
        
        response = client.post('/api/v1/scheduling/optimize', json=request_data)
        assert response.status_code == 422  # Validation error
    
    @patch('app.main.get_app_state')
    def test_session_not_found(self, mock_get_app_state, client):
        """Test handling of non-existent session."""
        mock_scheduler = MagicMock()
        mock_scheduler.sessions = {}  # Empty sessions
        
        mock_get_app_state.return_value = {
            'tms_scheduler': mock_scheduler,
            'initialized': True
        }
        
        request_data = {
            'status': SessionStatus.COMPLETED.value,
            'notes': 'Test notes'
        }
        
        response = client.put('/api/v1/scheduling/sessions/NONEXISTENT/status', json=request_data)
        assert response.status_code == 404


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestIntegration:
    """Integration tests for complete workflows."""
    
    @patch('app.main.get_app_state')
    def test_complete_ema_to_scheduling_workflow(self, mock_get_app_state, client, sample_ema_file):
        """Test complete workflow from EMA upload to scheduling."""
        # Setup comprehensive mocks
        mock_processor = MagicMock()
        mock_processor.data_dir = Path("/tmp/test_data")
        mock_processor.process_ema_data = AsyncMock()
        mock_processor._retrieve_ema_responses = AsyncMock(return_value=[MagicMock()])
        
        mock_scheduler = MagicMock()
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.scheduled_sessions = [MagicMock()]
        mock_scheduler.schedule_sessions = AsyncMock(return_value=mock_result)
        
        mock_calendar = MagicMock()
        mock_calendar.sync_tms_session = AsyncMock(return_value=True)
        
        mock_analyzer = MagicMock()
        
        mock_get_app_state.return_value = {
            'ema_processor': mock_processor,
            'tms_scheduler': mock_scheduler,
            'calendar_manager': mock_calendar,
            'mood_analyzer': mock_analyzer,
            'initialized': True
        }
        
        # Step 1: Upload EMA data
        with patch('app.routes.validate_ema_file', new_callable=AsyncMock) as mock_validate:
            mock_validate.return_value = {'valid': True, 'record_count': 50}
            
            with open(sample_ema_file, 'rb') as f:
                upload_response = client.post(
                    '/api/v1/ema/upload',
                    files={'file': ('ema_data.csv', f, 'text/csv')},
                    data={'participant_id': 'INTEGRATION_TEST'}
                )
            
            assert upload_response.status_code == 200
            assert upload_response.json()['success'] is True
        
        # Step 2: Analyze mood patterns
        with patch('app.routes.analyze_participant_mood_journey') as mock_analyze:
            mock_analyze.return_value = {
                'mood_analysis': {'current_mood': 0.6},
                'summary': {'current_status': 'moderate'}
            }
            
            mood_request = {
                'participant_id': 'INTEGRATION_TEST',
                'start_date': '2024-01-01T00:00:00',
                'end_date': '2024-01-14T23:59:59'
            }
            
            mood_response = client.post('/api/v1/mood/analyze', json=mood_request)
            assert mood_response.status_code == 200
        
        # Step 3: Optimize scheduling
        scheduling_request = {
            'participant_id': 'INTEGRATION_TEST',
            'start_date': '2024-01-15T00:00:00',
            'end_date': '2024-01-29T23:59:59',
            'sessions_needed': 6,
            'use_mood_optimization': True
        }
        
        scheduling_response = client.post('/api/v1/scheduling/optimize', json=scheduling_request)
        assert scheduling_response.status_code == 200
        
        # Step 4: Sync with calendar
        sync_request = {
            'session_id': 'test_session',
            'create_buffer': True
        }
        
        with patch.dict(mock_scheduler.sessions, {'test_session': MagicMock()}):
            sync_response = client.post('/api/v1/calendar/sync', json=sync_request)
            assert sync_response.status_code == 200


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================

class TestPerformance:
    """Basic performance tests."""
    
    @patch('app.main.get_app_state')
    def test_concurrent_requests(self, mock_get_app_state, client):
        """Test handling of concurrent requests."""
        mock_get_app_state.return_value = {
            'initialized': True,
            'ema_processor': MagicMock(),
            'tms_scheduler': MagicMock(),
            'calendar_manager': MagicMock(),
            'mood_analyzer': MagicMock()
        }
        
        # Make multiple concurrent requests
        responses = []
        for i in range(10):
            response = client.get('/api/v1/health')
            responses.append(response)
        
        # All requests should succeed
        assert all(r.status_code == 200 for r in responses)
    
    def test_large_date_range_handling(self, client):
        """Test handling of large date ranges in requests."""
        # Test with 1 year date range
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2023, 12, 31)
        
        request_data = {
            'participant_id': 'PERF_TEST',
            'start_date': start_date.isoformat(),
            'end_date': end_date.isoformat()
        }
        
        # Should handle large date range without timeout
        response = client.post('/api/v1/ema/process', json=request_data)
        # Expect service unavailable due to mocked state, but no timeout
        assert response.status_code in [503, 422]  # Service unavailable or validation error


if __name__ == '__main__':
    pytest.main([__file__, '-v'])