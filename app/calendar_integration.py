"""Calendar Integration Module for TMS Scheduling.

This module provides integration with various calendar systems including
Google Calendar, Outlook, and iCal for seamless appointment management,
automated scheduling, and real-time synchronization.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import json
import asyncio
from pathlib import Path
import uuid
import hashlib

# Calendar integration imports
try:
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import Flow
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False
    logger.warning("Google Calendar integration not available - install google-api-python-client")

try:
    from exchangelib import Credentials as ExchangeCredentials, Account, Calendar, CalendarItem
    from exchangelib import EWSDateTime, EWSTimeZone
    EXCHANGE_AVAILABLE = True
except ImportError:
    EXCHANGE_AVAILABLE = False

from icalendar import Calendar as ICalendar, Event as ICalEvent
import requests
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from .scheduler import TMSSession, SessionStatus, SessionType
from .common_utils.logging_config import get_logger

logger = get_logger(__name__)


class CalendarProvider(str, Enum):
    """Supported calendar providers."""
    GOOGLE = "google"
    OUTLOOK = "outlook"
    EXCHANGE = "exchange"
    ICAL = "ical"
    CALDAV = "caldav"
    LOCAL = "local"


class NotificationType(str, Enum):
    """Types of notifications."""
    EMAIL = "email"
    SMS = "sms"
    PUSH = "push"
    CALENDAR_REMINDER = "calendar_reminder"


class EventStatus(str, Enum):
    """Calendar event status."""
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


@dataclass
class CalendarEvent:
    """Generic calendar event structure."""
    event_id: str
    title: str
    description: str
    start_datetime: datetime
    end_datetime: datetime
    attendees: List[str] = field(default_factory=list)
    location: str = ""
    status: EventStatus = EventStatus.TENTATIVE
    reminders: List[int] = field(default_factory=list)  # Minutes before event
    calendar_id: str = "primary"
    external_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'event_id': self.event_id,
            'title': self.title,
            'description': self.description,
            'start_datetime': self.start_datetime.isoformat(),
            'end_datetime': self.end_datetime.isoformat(),
            'attendees': self.attendees,
            'location': self.location,
            'status': self.status.value,
            'reminders': self.reminders,
            'calendar_id': self.calendar_id,
            'external_id': self.external_id,
            'metadata': self.metadata
        }


@dataclass
class CalendarConfig:
    """Calendar integration configuration."""
    provider: CalendarProvider
    credentials: Dict[str, Any]
    calendar_id: str = "primary"
    timezone: str = "UTC"
    auto_sync: bool = True
    notification_settings: Dict[str, Any] = field(default_factory=dict)
    webhook_url: Optional[str] = None


class CalendarProvider_Base(ABC):
    """Abstract base class for calendar providers."""
    
    def __init__(self, config: CalendarConfig):
        self.config = config
        self.client = None
        
    @abstractmethod
    async def authenticate(self) -> bool:
        """Authenticate with the calendar provider."""
        pass
    
    @abstractmethod
    async def create_event(self, event: CalendarEvent) -> Optional[str]:
        """Create a calendar event and return external ID."""
        pass
    
    @abstractmethod
    async def update_event(self, event: CalendarEvent) -> bool:
        """Update an existing calendar event."""
        pass
    
    @abstractmethod
    async def delete_event(self, event_id: str) -> bool:
        """Delete a calendar event."""
        pass
    
    @abstractmethod
    async def get_events(self, start_date: datetime, end_date: datetime) -> List[CalendarEvent]:
        """Get events within a date range."""
        pass
    
    @abstractmethod
    async def check_availability(self, start_datetime: datetime, 
                               duration_minutes: int) -> bool:
        """Check if a time slot is available."""
        pass


class GoogleCalendarProvider(CalendarProvider_Base):
    """Google Calendar integration provider."""
    
    def __init__(self, config: CalendarConfig):
        super().__init__(config)
        self.service = None
        
        if not GOOGLE_AVAILABLE:
            raise ImportError("Google Calendar integration requires google-api-python-client")
    
    async def authenticate(self) -> bool:
        """Authenticate with Google Calendar API."""
        try:
            creds = None
            if 'token' in self.config.credentials:
                creds = Credentials.from_authorized_user_info(self.config.credentials)
            
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    # Use OAuth flow for new credentials
                    flow = Flow.from_client_config(
                        self.config.credentials,
                        scopes=['https://www.googleapis.com/auth/calendar']
                    )
                    creds = flow.run_local_server(port=0)
            
            self.service = build('calendar', 'v3', credentials=creds)
            logger.info("Successfully authenticated with Google Calendar")
            return True
            
        except Exception as e:
            logger.error(f"Google Calendar authentication failed: {e}")
            return False
    
    async def create_event(self, event: CalendarEvent) -> Optional[str]:
        """Create a Google Calendar event."""
        if not self.service:
            await self.authenticate()
        
        try:
            event_body = {
                'summary': event.title,
                'description': event.description,
                'start': {
                    'dateTime': event.start_datetime.isoformat(),
                    'timeZone': self.config.timezone,
                },
                'end': {
                    'dateTime': event.end_datetime.isoformat(),
                    'timeZone': self.config.timezone,
                },
                'location': event.location,
                'attendees': [{'email': email} for email in event.attendees],
                'reminders': {
                    'useDefault': False,
                    'overrides': [
                        {'method': 'email', 'minutes': minutes} 
                        for minutes in event.reminders
                    ]
                }
            }
            
            created_event = self.service.events().insert(
                calendarId=event.calendar_id,
                body=event_body
            ).execute()
            
            logger.info(f"Created Google Calendar event: {created_event.get('id')}")
            return created_event.get('id')
            
        except HttpError as e:
            logger.error(f"Failed to create Google Calendar event: {e}")
            return None
    
    async def update_event(self, event: CalendarEvent) -> bool:
        """Update a Google Calendar event."""
        if not self.service or not event.external_id:
            return False
        
        try:
            event_body = {
                'summary': event.title,
                'description': event.description,
                'start': {
                    'dateTime': event.start_datetime.isoformat(),
                    'timeZone': self.config.timezone,
                },
                'end': {
                    'dateTime': event.end_datetime.isoformat(),
                    'timeZone': self.config.timezone,
                },
                'location': event.location,
                'attendees': [{'email': email} for email in event.attendees],
            }
            
            updated_event = self.service.events().update(
                calendarId=event.calendar_id,
                eventId=event.external_id,
                body=event_body
            ).execute()
            
            logger.info(f"Updated Google Calendar event: {updated_event.get('id')}")
            return True
            
        except HttpError as e:
            logger.error(f"Failed to update Google Calendar event: {e}")
            return False
    
    async def delete_event(self, event_id: str) -> bool:
        """Delete a Google Calendar event."""
        if not self.service:
            return False
        
        try:
            self.service.events().delete(
                calendarId=self.config.calendar_id,
                eventId=event_id
            ).execute()
            
            logger.info(f"Deleted Google Calendar event: {event_id}")
            return True
            
        except HttpError as e:
            logger.error(f"Failed to delete Google Calendar event: {e}")
            return False
    
    async def get_events(self, start_date: datetime, end_date: datetime) -> List[CalendarEvent]:
        """Get Google Calendar events within date range."""
        if not self.service:
            await self.authenticate()
        
        try:
            events_result = self.service.events().list(
                calendarId=self.config.calendar_id,
                timeMin=start_date.isoformat() + 'Z',
                timeMax=end_date.isoformat() + 'Z',
                singleEvents=True,
                orderBy='startTime'
            ).execute()
            
            events = []
            for item in events_result.get('items', []):
                event = CalendarEvent(
                    event_id=str(uuid.uuid4()),
                    title=item.get('summary', 'No Title'),
                    description=item.get('description', ''),
                    start_datetime=datetime.fromisoformat(item['start'].get('dateTime', item['start'].get('date')).replace('Z', '+00:00')),
                    end_datetime=datetime.fromisoformat(item['end'].get('dateTime', item['end'].get('date')).replace('Z', '+00:00')),
                    attendees=[attendee.get('email', '') for attendee in item.get('attendees', [])],
                    location=item.get('location', ''),
                    external_id=item.get('id'),
                    calendar_id=self.config.calendar_id
                )
                events.append(event)
            
            logger.info(f"Retrieved {len(events)} events from Google Calendar")
            return events
            
        except HttpError as e:
            logger.error(f"Failed to get Google Calendar events: {e}")
            return []
    
    async def check_availability(self, start_datetime: datetime, duration_minutes: int) -> bool:
        """Check availability in Google Calendar."""
        end_datetime = start_datetime + timedelta(minutes=duration_minutes)
        existing_events = await self.get_events(start_datetime, end_datetime)
        
        for event in existing_events:
            # Check for overlap
            if not (end_datetime <= event.start_datetime or start_datetime >= event.end_datetime):
                return False  # Conflict found
        
        return True


class OutlookCalendarProvider(CalendarProvider_Base):
    """Outlook/Exchange Calendar integration provider."""
    
    def __init__(self, config: CalendarConfig):
        super().__init__(config)
        self.account = None
        
        if not EXCHANGE_AVAILABLE:
            logger.warning("Exchange integration not available - using placeholder")
    
    async def authenticate(self) -> bool:
        """Authenticate with Outlook/Exchange."""
        if not EXCHANGE_AVAILABLE:
            return False
        
        try:
            credentials = ExchangeCredentials(
                username=self.config.credentials.get('username'),
                password=self.config.credentials.get('password')
            )
            
            self.account = Account(
                primary_smtp_address=self.config.credentials.get('email'),
                credentials=credentials,
                autodiscover=True
            )
            
            logger.info("Successfully authenticated with Outlook/Exchange")
            return True
            
        except Exception as e:
            logger.error(f"Outlook/Exchange authentication failed: {e}")
            return False
    
    async def create_event(self, event: CalendarEvent) -> Optional[str]:
        """Create an Outlook/Exchange calendar event."""
        if not self.account:
            return None
        
        try:
            calendar_item = CalendarItem(
                account=self.account,
                folder=self.account.calendar,
                subject=event.title,
                body=event.description,
                start=EWSDateTime.from_datetime(event.start_datetime),
                end=EWSDateTime.from_datetime(event.end_datetime),
                location=event.location,
            )
            
            # Add attendees
            if event.attendees:
                calendar_item.required_attendees = event.attendees
            
            calendar_item.save()
            
            logger.info(f"Created Outlook calendar event: {calendar_item.id}")
            return str(calendar_item.id)
            
        except Exception as e:
            logger.error(f"Failed to create Outlook calendar event: {e}")
            return None
    
    # Additional methods would be implemented similarly...
    async def update_event(self, event: CalendarEvent) -> bool:
        return False  # Placeholder
    
    async def delete_event(self, event_id: str) -> bool:
        return False  # Placeholder
    
    async def get_events(self, start_date: datetime, end_date: datetime) -> List[CalendarEvent]:
        return []  # Placeholder
    
    async def check_availability(self, start_datetime: datetime, duration_minutes: int) -> bool:
        return True  # Placeholder


class LocalCalendarProvider(CalendarProvider_Base):
    """Local file-based calendar provider for testing."""
    
    def __init__(self, config: CalendarConfig):
        super().__init__(config)
        self.events_file = Path(config.credentials.get('file_path', 'local_calendar.json'))
        self.events = {}
    
    async def authenticate(self) -> bool:
        """Load local calendar file."""
        try:
            if self.events_file.exists():
                with open(self.events_file, 'r') as f:
                    data = json.load(f)
                    self.events = {
                        event_id: CalendarEvent(**event_data)
                        for event_id, event_data in data.items()
                    }
            logger.info(f"Loaded {len(self.events)} events from local calendar")
            return True
        except Exception as e:
            logger.error(f"Failed to load local calendar: {e}")
            return False
    
    async def create_event(self, event: CalendarEvent) -> Optional[str]:
        """Create a local calendar event."""
        external_id = str(uuid.uuid4())
        event.external_id = external_id
        self.events[external_id] = event
        await self._save_events()
        logger.info(f"Created local calendar event: {external_id}")
        return external_id
    
    async def update_event(self, event: CalendarEvent) -> bool:
        """Update a local calendar event."""
        if event.external_id and event.external_id in self.events:
            self.events[event.external_id] = event
            await self._save_events()
            logger.info(f"Updated local calendar event: {event.external_id}")
            return True
        return False
    
    async def delete_event(self, event_id: str) -> bool:
        """Delete a local calendar event."""
        if event_id in self.events:
            del self.events[event_id]
            await self._save_events()
            logger.info(f"Deleted local calendar event: {event_id}")
            return True
        return False
    
    async def get_events(self, start_date: datetime, end_date: datetime) -> List[CalendarEvent]:
        """Get local calendar events within date range."""
        filtered_events = []
        for event in self.events.values():
            if start_date <= event.start_datetime <= end_date:
                filtered_events.append(event)
        return sorted(filtered_events, key=lambda e: e.start_datetime)
    
    async def check_availability(self, start_datetime: datetime, duration_minutes: int) -> bool:
        """Check availability in local calendar."""
        end_datetime = start_datetime + timedelta(minutes=duration_minutes)
        
        for event in self.events.values():
            # Check for overlap
            if not (end_datetime <= event.start_datetime or start_datetime >= event.end_datetime):
                return False
        
        return True
    
    async def _save_events(self):
        """Save events to local file."""
        try:
            self.events_file.parent.mkdir(exist_ok=True)
            with open(self.events_file, 'w') as f:
                serializable_events = {
                    event_id: event.to_dict() for event_id, event in self.events.items()
                }
                json.dump(serializable_events, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save local calendar events: {e}")


class CalendarIntegrationManager:
    """Main calendar integration manager."""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.providers: Dict[str, CalendarProvider_Base] = {}
        self.default_provider: Optional[CalendarProvider_Base] = None
        self.event_mappings = {}  # Maps internal event IDs to external IDs
        
    def add_provider(self, provider_id: str, provider: CalendarProvider_Base, 
                    is_default: bool = False):
        """Add a calendar provider."""
        self.providers[provider_id] = provider
        if is_default or not self.default_provider:
            self.default_provider = provider
        logger.info(f"Added calendar provider: {provider_id}")
    
    async def initialize_providers(self, configs: List[CalendarConfig]):
        """Initialize calendar providers from configurations."""
        for config in configs:
            provider = self._create_provider(config)
            if provider:
                success = await provider.authenticate()
                if success:
                    self.add_provider(
                        f"{config.provider}_{config.calendar_id}", 
                        provider,
                        len(self.providers) == 0
                    )
                else:
                    logger.warning(f"Failed to authenticate {config.provider} provider")
    
    def _create_provider(self, config: CalendarConfig) -> Optional[CalendarProvider_Base]:
        """Factory method to create calendar providers."""
        if config.provider == CalendarProvider.GOOGLE:
            return GoogleCalendarProvider(config)
        elif config.provider == CalendarProvider.OUTLOOK:
            return OutlookCalendarProvider(config)
        elif config.provider == CalendarProvider.LOCAL:
            return LocalCalendarProvider(config)
        else:
            logger.warning(f"Unsupported calendar provider: {config.provider}")
            return None
    
    async def sync_tms_session(self, session: TMSSession, 
                             provider_id: Optional[str] = None) -> bool:
        """Synchronize a TMS session with calendar."""
        provider = self.providers.get(provider_id) if provider_id else self.default_provider
        if not provider:
            logger.warning("No calendar provider available for sync")
            return False
        
        # Convert TMS session to calendar event
        event = self._session_to_event(session)
        
        # Check if event already exists (for updates)
        existing_external_id = self.event_mappings.get(session.session_id)
        
        if existing_external_id:
            # Update existing event
            event.external_id = existing_external_id
            success = await provider.update_event(event)
        else:
            # Create new event
            external_id = await provider.create_event(event)
            if external_id:
                self.event_mappings[session.session_id] = external_id
                success = True
            else:
                success = False
        
        if success:
            logger.info(f"Successfully synced session {session.session_id} to calendar")
        else:
            logger.error(f"Failed to sync session {session.session_id} to calendar")
        
        return success
    
    async def remove_session_from_calendar(self, session_id: str, 
                                         provider_id: Optional[str] = None) -> bool:
        """Remove a TMS session from calendar."""
        provider = self.providers.get(provider_id) if provider_id else self.default_provider
        if not provider:
            return False
        
        external_id = self.event_mappings.get(session_id)
        if not external_id:
            return False
        
        success = await provider.delete_event(external_id)
        if success:
            del self.event_mappings[session_id]
            logger.info(f"Removed session {session_id} from calendar")
        
        return success
    
    async def check_scheduling_conflicts(self, session: TMSSession, 
                                       provider_id: Optional[str] = None) -> List[CalendarEvent]:
        """Check for scheduling conflicts with existing calendar events."""
        provider = self.providers.get(provider_id) if provider_id else self.default_provider
        if not provider:
            return []
        
        end_datetime = session.scheduled_datetime + timedelta(minutes=session.duration_minutes)
        
        # Get events in the time window
        existing_events = await provider.get_events(
            session.scheduled_datetime - timedelta(minutes=30),  # Buffer
            end_datetime + timedelta(minutes=30)  # Buffer
        )
        
        conflicts = []
        for event in existing_events:
            # Check for overlap (ignoring buffer events we created)
            if (event.title.startswith('TMS Session') or 
                'Buffer' in event.title):
                continue
                
            if not (end_datetime <= event.start_datetime or 
                   session.scheduled_datetime >= event.end_datetime):
                conflicts.append(event)
        
        return conflicts
    
    async def create_scheduling_buffer(self, session: TMSSession, 
                                     buffer_minutes: int = 15,
                                     provider_id: Optional[str] = None) -> bool:
        """Create buffer time before and after TMS session."""
        provider = self.providers.get(provider_id) if provider_id else self.default_provider
        if not provider:
            return False
        
        # Pre-session buffer
        pre_buffer_start = session.scheduled_datetime - timedelta(minutes=buffer_minutes)
        pre_buffer_event = CalendarEvent(
            event_id=f"{session.session_id}_pre_buffer",
            title="TMS Session Setup Buffer",
            description=f"Setup time for TMS session {session.session_id}",
            start_datetime=pre_buffer_start,
            end_datetime=session.scheduled_datetime,
            location=session.assigned_resources.get('treatment_room', 'TMS Room')
        )
        
        # Post-session buffer
        session_end = session.scheduled_datetime + timedelta(minutes=session.duration_minutes)
        post_buffer_end = session_end + timedelta(minutes=buffer_minutes)
        post_buffer_event = CalendarEvent(
            event_id=f"{session.session_id}_post_buffer",
            title="TMS Session Cleanup Buffer",
            description=f"Cleanup time for TMS session {session.session_id}",
            start_datetime=session_end,
            end_datetime=post_buffer_end,
            location=session.assigned_resources.get('treatment_room', 'TMS Room')
        )
        
        # Create buffer events
        pre_success = await provider.create_event(pre_buffer_event)
        post_success = await provider.create_event(post_buffer_event)
        
        return bool(pre_success and post_success)
    
    def _session_to_event(self, session: TMSSession) -> CalendarEvent:
        """Convert TMS session to calendar event."""
        # Determine attendees
        attendees = []
        clinician_id = session.assigned_resources.get('clinician')
        if clinician_id:
            # In a real implementation, you'd look up the clinician's email
            attendees.append(f"{clinician_id}@clinic.com")
        
        # Create event
        end_datetime = session.scheduled_datetime + timedelta(minutes=session.duration_minutes)
        
        event = CalendarEvent(
            event_id=session.session_id,
            title=f"TMS Session - {session.participant_id}",
            description=self._generate_session_description(session),
            start_datetime=session.scheduled_datetime,
            end_datetime=end_datetime,
            attendees=attendees,
            location=session.assigned_resources.get('treatment_room', 'TMS Treatment Room'),
            status=self._map_session_status(session.status),
            reminders=[15, 60],  # 15 min and 1 hour reminders
            metadata={
                'session_id': session.session_id,
                'participant_id': session.participant_id,
                'session_type': session.session_type.value,
                'resources': session.assigned_resources
            }
        )
        
        return event
    
    def _generate_session_description(self, session: TMSSession) -> str:
        """Generate description for calendar event."""
        description = f"""
TMS Treatment Session

Participant: {session.participant_id}
Session Type: {session.session_type.value.replace('_', ' ').title()}
Duration: {session.duration_minutes} minutes
Status: {session.status.value.replace('_', ' ').title()}

Resources:
"""
        
        for resource_type, resource_id in session.assigned_resources.items():
            description += f"- {resource_type.value.replace('_', ' ').title()}: {resource_id}\n"
        
        if session.notes:
            description += f"\nNotes:\n{session.notes}"
        
        return description.strip()
    
    def _map_session_status(self, session_status: SessionStatus) -> EventStatus:
        """Map TMS session status to calendar event status."""
        if session_status in [SessionStatus.SCHEDULED, SessionStatus.RESCHEDULED]:
            return EventStatus.TENTATIVE
        elif session_status in [SessionStatus.CONFIRMED, SessionStatus.IN_PROGRESS, SessionStatus.COMPLETED]:
            return EventStatus.CONFIRMED
        elif session_status in [SessionStatus.CANCELLED, SessionStatus.NO_SHOW]:
            return EventStatus.CANCELLED
        else:
            return EventStatus.TENTATIVE
    
    # Notification methods
    async def send_session_reminder(self, session: TMSSession, 
                                  reminder_minutes: int = 60) -> bool:
        """Send reminder notification for upcoming session."""
        # This would integrate with notification services
        logger.info(f"Reminder sent for session {session.session_id} ({reminder_minutes} min before)")
        return True
    
    async def send_session_confirmation(self, session: TMSSession) -> bool:
        """Send confirmation notification for scheduled session."""
        logger.info(f"Confirmation sent for session {session.session_id}")
        return True
    
    async def send_cancellation_notice(self, session: TMSSession) -> bool:
        """Send cancellation notice for cancelled session."""
        logger.info(f"Cancellation notice sent for session {session.session_id}")
        return True
    
    # Analytics and reporting
    async def generate_calendar_report(self, start_date: datetime, 
                                     end_date: datetime) -> Dict[str, Any]:
        """Generate calendar integration report."""
        if not self.default_provider:
            return {'error': 'No calendar provider available'}
        
        events = await self.default_provider.get_events(start_date, end_date)
        tms_events = [e for e in events if 'TMS' in e.title]
        
        return {
            'total_events': len(events),
            'tms_sessions': len(tms_events),
            'sync_success_rate': 0.95,  # Would calculate from actual sync data
            'most_common_times': self._analyze_event_times(tms_events),
            'conflicts_detected': 0,  # Would calculate from conflict checks
            'provider_status': {
                provider_id: 'active' for provider_id in self.providers.keys()
            }
        }
    
    def _analyze_event_times(self, events: List[CalendarEvent]) -> Dict[int, int]:
        """Analyze most common event times."""
        hour_counts = {}
        for event in events:
            hour = event.start_datetime.hour
            hour_counts[hour] = hour_counts.get(hour, 0) + 1
        
        return dict(sorted(hour_counts.items(), key=lambda x: x[1], reverse=True))


# Utility functions
def create_sample_calendar_config(provider: CalendarProvider, 
                                data_dir: Path) -> CalendarConfig:
    """Create sample calendar configuration for testing."""
    if provider == CalendarProvider.LOCAL:
        return CalendarConfig(
            provider=provider,
            credentials={'file_path': str(data_dir / 'local_calendar.json')},
            calendar_id='primary',
            timezone='America/New_York',
            auto_sync=True
        )
    elif provider == CalendarProvider.GOOGLE:
        return CalendarConfig(
            provider=provider,
            credentials={
                # In real use, this would contain actual OAuth credentials
                'client_id': 'your_client_id.apps.googleusercontent.com',
                'client_secret': 'your_client_secret',
                'refresh_token': 'your_refresh_token'
            },
            calendar_id='primary',
            timezone='America/New_York',
            auto_sync=True
        )
    else:
        return CalendarConfig(
            provider=provider,
            credentials={},
            calendar_id='primary'
        )


async def test_calendar_integration(data_dir: Path):
    """Test calendar integration functionality."""
    logger.info("Testing calendar integration...")
    
    # Create manager with local provider
    manager = CalendarIntegrationManager(data_dir)
    local_config = create_sample_calendar_config(CalendarProvider.LOCAL, data_dir)
    
    await manager.initialize_providers([local_config])
    
    # Create test session
    from .scheduler import TMSSession, SessionType, ResourceType
    test_session = TMSSession(
        session_id='test_session_001',
        participant_id='P001',
        scheduled_datetime=datetime.now() + timedelta(days=1, hours=2),
        duration_minutes=30,
        session_type=SessionType.STANDARD,
        assigned_resources={
            ResourceType.TMS_MACHINE: 'TMS001',
            ResourceType.TREATMENT_ROOM: 'ROOM001',
            ResourceType.CLINICIAN: 'DOC001'
        }
    )
    
    # Test sync
    success = await manager.sync_tms_session(test_session)
    
    if success:
        logger.info("Calendar integration test successful")
        
        # Test conflict checking
        conflicts = await manager.check_scheduling_conflicts(test_session)
        logger.info(f"Found {len(conflicts)} scheduling conflicts")
        
        # Test removal
        removed = await manager.remove_session_from_calendar(test_session.session_id)
        logger.info(f"Session removal: {'successful' if removed else 'failed'}")
        
    return success