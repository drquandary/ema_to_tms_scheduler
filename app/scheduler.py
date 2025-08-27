"""Intelligent TMS Scheduling Module.

This module provides advanced scheduling algorithms that optimize TMS session
timing based on mood patterns, participant availability, resource constraints,
and clinical protocols.
"""

from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Tuple, Any, Set
from enum import Enum
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
import json
from pathlib import Path

from .ema_processor import EMAResponse
from .mood_analyzer import MoodAnalyzer, MoodTrendType
from .common_utils.logging_config import get_logger

logger = get_logger(__name__)


class SessionStatus(str, Enum):
    """TMS session status types."""
    SCHEDULED = "scheduled"
    CONFIRMED = "confirmed"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    RESCHEDULED = "rescheduled"
    NO_SHOW = "no_show"


class SessionType(str, Enum):
    """TMS session types."""
    STANDARD = "standard"
    INTENSIVE = "intensive" 
    MAINTENANCE = "maintenance"
    ASSESSMENT = "assessment"
    FOLLOWUP = "followup"


class ResourceType(str, Enum):
    """Resource types for scheduling."""
    TMS_MACHINE = "tms_machine"
    TREATMENT_ROOM = "treatment_room"
    CLINICIAN = "clinician"
    TECHNICIAN = "technician"


class SchedulingPriority(str, Enum):
    """Scheduling priority levels."""
    URGENT = "urgent"
    HIGH = "high"
    STANDARD = "standard"
    LOW = "low"


@dataclass
class Resource:
    """Resource definition for scheduling."""
    resource_id: str
    resource_type: ResourceType
    name: str
    availability_hours: Dict[int, List[Tuple[time, time]]]  # day_of_week -> [(start, end)]
    capabilities: List[str] = field(default_factory=list)
    location: Optional[str] = None
    max_concurrent_sessions: int = 1
    
    def is_available(self, target_datetime: datetime, duration_minutes: int) -> bool:
        """Check if resource is available at specified time."""
        day_of_week = target_datetime.weekday()
        target_time = target_datetime.time()
        end_time = (target_datetime + timedelta(minutes=duration_minutes)).time()
        
        if day_of_week not in self.availability_hours:
            return False
            
        for start, end in self.availability_hours[day_of_week]:
            if start <= target_time and end_time <= end:
                return True
        return False


@dataclass
class Participant:
    """Participant information for scheduling."""
    participant_id: str
    name: str
    protocol_type: str
    sessions_per_week: int
    session_duration_minutes: int = 30
    preferred_times: List[Tuple[int, time, time]] = field(default_factory=list)  # [(day_of_week, start, end)]
    blackout_periods: List[Tuple[datetime, datetime]] = field(default_factory=list)
    priority: SchedulingPriority = SchedulingPriority.STANDARD
    mood_based_scheduling: bool = True
    contact_info: Dict[str, str] = field(default_factory=dict)
    
    def is_available(self, target_datetime: datetime, duration_minutes: int) -> bool:
        """Check if participant is available at specified time."""
        # Check blackout periods
        session_end = target_datetime + timedelta(minutes=duration_minutes)
        for blackout_start, blackout_end in self.blackout_periods:
            if not (session_end <= blackout_start or target_datetime >= blackout_end):
                return False
        
        # Check preferred times if specified
        if self.preferred_times:
            day_of_week = target_datetime.weekday()
            target_time = target_datetime.time()
            end_time = session_end.time()
            
            for pref_day, pref_start, pref_end in self.preferred_times:
                if (pref_day == day_of_week and 
                    pref_start <= target_time and end_time <= pref_end):
                    return True
            return False
        
        return True


@dataclass
class TMSSession:
    """TMS session definition."""
    session_id: str
    participant_id: str
    scheduled_datetime: datetime
    duration_minutes: int
    session_type: SessionType
    status: SessionStatus = SessionStatus.SCHEDULED
    assigned_resources: Dict[ResourceType, str] = field(default_factory=dict)
    mood_score_pre: Optional[float] = None
    mood_score_post: Optional[float] = None
    notes: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def update_status(self, new_status: SessionStatus, notes: str = ""):
        """Update session status with timestamp."""
        self.status = new_status
        self.updated_at = datetime.now()
        if notes:
            self.notes += f"\n{datetime.now()}: {notes}"


class SchedulingConstraint(ABC):
    """Abstract base class for scheduling constraints."""
    
    @abstractmethod
    def is_satisfied(self, session: TMSSession, context: Dict[str, Any]) -> bool:
        """Check if constraint is satisfied for a given session."""
        pass
    
    @abstractmethod
    def get_violation_penalty(self, session: TMSSession, context: Dict[str, Any]) -> float:
        """Get penalty score for constraint violation (0-1)."""
        pass


class MoodBasedConstraint(SchedulingConstraint):
    """Constraint based on mood analysis results."""
    
    def __init__(self, min_mood_threshold: float = 0.3):
        self.min_mood_threshold = min_mood_threshold
    
    def is_satisfied(self, session: TMSSession, context: Dict[str, Any]) -> bool:
        mood_data = context.get('mood_analysis', {})
        current_mood = mood_data.get('current_mood', 0.5)
        return current_mood >= self.min_mood_threshold
    
    def get_violation_penalty(self, session: TMSSession, context: Dict[str, Any]) -> float:
        mood_data = context.get('mood_analysis', {})
        current_mood = mood_data.get('current_mood', 0.5)
        if current_mood < self.min_mood_threshold:
            return (self.min_mood_threshold - current_mood) / self.min_mood_threshold
        return 0.0


class ResourceAvailabilityConstraint(SchedulingConstraint):
    """Constraint for resource availability."""
    
    def __init__(self, resources: Dict[str, Resource]):
        self.resources = resources
    
    def is_satisfied(self, session: TMSSession, context: Dict[str, Any]) -> bool:
        for resource_type, resource_id in session.assigned_resources.items():
            resource = self.resources.get(resource_id)
            if not resource or not resource.is_available(
                session.scheduled_datetime, session.duration_minutes
            ):
                return False
        return True
    
    def get_violation_penalty(self, session: TMSSession, context: Dict[str, Any]) -> float:
        violations = 0
        total_resources = len(session.assigned_resources)
        
        for resource_type, resource_id in session.assigned_resources.items():
            resource = self.resources.get(resource_id)
            if not resource or not resource.is_available(
                session.scheduled_datetime, session.duration_minutes
            ):
                violations += 1
        
        return violations / total_resources if total_resources > 0 else 1.0


class ParticipantPreferenceConstraint(SchedulingConstraint):
    """Constraint for participant preferences."""
    
    def __init__(self, participants: Dict[str, Participant]):
        self.participants = participants
    
    def is_satisfied(self, session: TMSSession, context: Dict[str, Any]) -> bool:
        participant = self.participants.get(session.participant_id)
        if not participant:
            return False
        return participant.is_available(session.scheduled_datetime, session.duration_minutes)
    
    def get_violation_penalty(self, session: TMSSession, context: Dict[str, Any]) -> float:
        participant = self.participants.get(session.participant_id)
        if not participant:
            return 1.0
        
        if not participant.is_available(session.scheduled_datetime, session.duration_minutes):
            return 0.8  # High penalty for participant unavailability
        return 0.0


@dataclass
class SchedulingRequest:
    """Request for scheduling optimization."""
    participant_id: str
    start_date: datetime
    end_date: datetime
    sessions_needed: int
    session_type: SessionType = SessionType.STANDARD
    priority: SchedulingPriority = SchedulingPriority.STANDARD
    constraints: Dict[str, Any] = field(default_factory=dict)
    preferences: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulingResult:
    """Result of scheduling optimization."""
    success: bool
    scheduled_sessions: List[TMSSession]
    unscheduled_sessions: int
    optimization_score: float
    constraint_violations: List[Dict[str, Any]]
    recommendations: Dict[str, Any]
    execution_time_seconds: float


class TMSScheduler:
    """Main TMS scheduling system with mood-based optimization."""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.mood_analyzer = MoodAnalyzer()
        self.participants: Dict[str, Participant] = {}
        self.resources: Dict[str, Resource] = {}
        self.sessions: Dict[str, TMSSession] = {}
        self.constraints: List[SchedulingConstraint] = []
        
        self._load_configuration()
        self._initialize_constraints()
    
    def _load_configuration(self):
        """Load scheduler configuration from files."""
        # Load participants
        participants_file = self.data_dir / "participants.json"
        if participants_file.exists():
            with open(participants_file, 'r') as f:
                participants_data = json.load(f)
                for p_data in participants_data:
                    participant = Participant(**p_data)
                    self.participants[participant.participant_id] = participant
        
        # Load resources
        resources_file = self.data_dir / "resources.json"
        if resources_file.exists():
            with open(resources_file, 'r') as f:
                resources_data = json.load(f)
                for r_data in resources_data:
                    # Convert time strings to time objects
                    availability = {}
                    for day, times in r_data.get('availability_hours', {}).items():
                        availability[int(day)] = [
                            (time.fromisoformat(t[0]), time.fromisoformat(t[1])) 
                            for t in times
                        ]
                    r_data['availability_hours'] = availability
                    
                    resource = Resource(**r_data)
                    self.resources[resource.resource_id] = resource
    
    def _initialize_constraints(self):
        """Initialize scheduling constraints."""
        self.constraints = [
            MoodBasedConstraint(min_mood_threshold=0.3),
            ResourceAvailabilityConstraint(self.resources),
            ParticipantPreferenceConstraint(self.participants)
        ]
    
    async def schedule_sessions(self, request: SchedulingRequest, 
                              ema_responses: List[EMAResponse]) -> SchedulingResult:
        """Main scheduling optimization method."""
        start_time = datetime.now()
        logger.info(f"Starting scheduling optimization for participant {request.participant_id}")
        
        # Analyze mood patterns
        mood_analysis = self.mood_analyzer.analyze_mood_patterns(ema_responses)
        scheduling_windows = self.mood_analyzer.identify_optimal_scheduling_windows(ema_responses)
        
        # Generate candidate sessions
        candidate_sessions = self._generate_candidate_sessions(request, mood_analysis, scheduling_windows)
        
        # Optimize schedule using constraint satisfaction
        optimized_sessions = self._optimize_schedule(candidate_sessions, mood_analysis)
        
        # Validate and finalize schedule
        final_sessions, violations = self._validate_schedule(optimized_sessions, mood_analysis)
        
        # Calculate optimization score
        optimization_score = self._calculate_optimization_score(final_sessions, violations, request)
        
        # Generate recommendations
        recommendations = self._generate_scheduling_recommendations(
            final_sessions, mood_analysis, scheduling_windows, violations
        )
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        result = SchedulingResult(
            success=len(final_sessions) > 0,
            scheduled_sessions=final_sessions,
            unscheduled_sessions=max(0, request.sessions_needed - len(final_sessions)),
            optimization_score=optimization_score,
            constraint_violations=violations,
            recommendations=recommendations,
            execution_time_seconds=execution_time
        )
        
        # Store scheduled sessions
        for session in final_sessions:
            self.sessions[session.session_id] = session
        
        logger.info(f"Scheduling completed: {len(final_sessions)}/{request.sessions_needed} sessions scheduled")
        return result
    
    def _generate_candidate_sessions(self, request: SchedulingRequest, 
                                   mood_analysis: Dict[str, Any],
                                   scheduling_windows: Dict[str, Any]) -> List[TMSSession]:
        """Generate candidate session times based on constraints and preferences."""
        candidates = []
        participant = self.participants.get(request.participant_id)
        
        if not participant:
            logger.warning(f"Participant not found: {request.participant_id}")
            return candidates
        
        # Get optimal scheduling windows from mood analysis
        optimal_windows = scheduling_windows.get('optimal_windows', {})
        recommendations = scheduling_windows.get('recommendations', {})
        
        # Determine preferred time slots
        preferred_hours = []
        if 'preferred_time_of_day' in recommendations:
            time_of_day = recommendations['preferred_time_of_day']
            if time_of_day == 'morning':
                preferred_hours = list(range(8, 12))
            elif time_of_day == 'afternoon':
                preferred_hours = list(range(13, 17))
            else:
                preferred_hours = list(range(18, 20))
        else:
            preferred_hours = list(range(9, 17))  # Default business hours
        
        # Generate time slots within date range
        current_date = request.start_date.date()
        end_date = request.end_date.date()
        session_count = 0
        
        while current_date <= end_date and session_count < request.sessions_needed * 3:  # Generate 3x candidates
            for hour in preferred_hours:
                candidate_datetime = datetime.combine(current_date, time(hour, 0))
                
                # Check if participant is available
                if participant.is_available(candidate_datetime, participant.session_duration_minutes):
                    # Find available resources
                    available_resources = self._find_available_resources(
                        candidate_datetime, participant.session_duration_minutes
                    )
                    
                    if available_resources:
                        session_id = f"{request.participant_id}_{candidate_datetime.strftime('%Y%m%d_%H%M')}"
                        session = TMSSession(
                            session_id=session_id,
                            participant_id=request.participant_id,
                            scheduled_datetime=candidate_datetime,
                            duration_minutes=participant.session_duration_minutes,
                            session_type=request.session_type,
                            assigned_resources=available_resources
                        )
                        candidates.append(session)
                        session_count += 1
            
            current_date += timedelta(days=1)
        
        logger.info(f"Generated {len(candidates)} candidate sessions")
        return candidates
    
    def _find_available_resources(self, target_datetime: datetime, 
                                duration_minutes: int) -> Dict[ResourceType, str]:
        """Find available resources for a given time slot."""
        available_resources = {}
        
        # Find TMS machine
        for resource_id, resource in self.resources.items():
            if (resource.resource_type == ResourceType.TMS_MACHINE and 
                resource.is_available(target_datetime, duration_minutes)):
                available_resources[ResourceType.TMS_MACHINE] = resource_id
                break
        
        # Find treatment room
        for resource_id, resource in self.resources.items():
            if (resource.resource_type == ResourceType.TREATMENT_ROOM and 
                resource.is_available(target_datetime, duration_minutes)):
                available_resources[ResourceType.TREATMENT_ROOM] = resource_id
                break
        
        # Find clinician
        for resource_id, resource in self.resources.items():
            if (resource.resource_type == ResourceType.CLINICIAN and 
                resource.is_available(target_datetime, duration_minutes)):
                available_resources[ResourceType.CLINICIAN] = resource_id
                break
        
        # Must have all required resources
        required_types = [ResourceType.TMS_MACHINE, ResourceType.TREATMENT_ROOM, ResourceType.CLINICIAN]
        if all(rt in available_resources for rt in required_types):
            return available_resources
        
        return {}
    
    def _optimize_schedule(self, candidate_sessions: List[TMSSession], 
                         mood_analysis: Dict[str, Any]) -> List[TMSSession]:
        """Optimize schedule using constraint satisfaction and scoring."""
        if not candidate_sessions:
            return []
        
        # Score each candidate session
        scored_sessions = []
        for session in candidate_sessions:
            score = self._calculate_session_score(session, mood_analysis)
            scored_sessions.append((session, score))
        
        # Sort by score (highest first)
        scored_sessions.sort(key=lambda x: x[1], reverse=True)
        
        # Select non-conflicting sessions
        selected_sessions = []
        used_resources = {}  # resource_id -> [(start_time, end_time)]
        
        for session, score in scored_sessions:
            if self._check_session_conflicts(session, used_resources):
                continue
            
            selected_sessions.append(session)
            
            # Mark resources as used
            for resource_id in session.assigned_resources.values():
                if resource_id not in used_resources:
                    used_resources[resource_id] = []
                
                session_end = session.scheduled_datetime + timedelta(minutes=session.duration_minutes)
                used_resources[resource_id].append((session.scheduled_datetime, session_end))
        
        logger.info(f"Optimized to {len(selected_sessions)} non-conflicting sessions")
        return selected_sessions
    
    def _calculate_session_score(self, session: TMSSession, mood_analysis: Dict[str, Any]) -> float:
        """Calculate scoring for a session based on multiple factors."""
        score = 0.0
        
        # Mood-based scoring
        current_mood = mood_analysis.get('basic_stats', {}).get('mean', 0.5)
        if current_mood < 0.4:
            score += 0.3  # Higher priority for low mood
        elif current_mood > 0.7:
            score += 0.1  # Lower priority for good mood
        else:
            score += 0.2  # Standard priority for moderate mood
        
        # Time of day scoring based on circadian patterns
        hour = session.scheduled_datetime.hour
        if 9 <= hour <= 11:  # Morning peak
            score += 0.2
        elif 14 <= hour <= 16:  # Afternoon secondary peak
            score += 0.15
        else:
            score += 0.05
        
        # Day of week scoring
        weekday = session.scheduled_datetime.weekday()
        if weekday < 5:  # Weekdays preferred
            score += 0.1
        
        # Trend-based scoring
        trend_type = mood_analysis.get('trend_analysis', {}).get('trend_type', 'stable')
        if trend_type == 'declining':
            score += 0.2  # Urgent scheduling for declining mood
        elif trend_type == 'improving':
            score += 0.05  # Standard scheduling for improving mood
        
        return min(score, 1.0)
    
    def _check_session_conflicts(self, session: TMSSession, 
                               used_resources: Dict[str, List[Tuple[datetime, datetime]]]) -> bool:
        """Check if session conflicts with already scheduled sessions."""
        session_start = session.scheduled_datetime
        session_end = session_start + timedelta(minutes=session.duration_minutes)
        
        for resource_id in session.assigned_resources.values():
            if resource_id in used_resources:
                for used_start, used_end in used_resources[resource_id]:
                    # Check for overlap
                    if not (session_end <= used_start or session_start >= used_end):
                        return True  # Conflict detected
        
        return False
    
    def _validate_schedule(self, sessions: List[TMSSession], 
                         mood_analysis: Dict[str, Any]) -> Tuple[List[TMSSession], List[Dict[str, Any]]]:
        """Validate final schedule against constraints."""
        valid_sessions = []
        violations = []
        
        context = {
            'mood_analysis': mood_analysis,
            'all_sessions': sessions
        }
        
        for session in sessions:
            session_violations = []
            
            for constraint in self.constraints:
                if not constraint.is_satisfied(session, context):
                    penalty = constraint.get_violation_penalty(session, context)
                    violation = {
                        'constraint_type': constraint.__class__.__name__,
                        'session_id': session.session_id,
                        'penalty_score': penalty,
                        'description': f"Constraint violation for session {session.session_id}"
                    }
                    session_violations.append(violation)
            
            if not session_violations or all(v['penalty_score'] < 0.5 for v in session_violations):
                valid_sessions.append(session)
            
            violations.extend(session_violations)
        
        return valid_sessions, violations
    
    def _calculate_optimization_score(self, sessions: List[TMSSession], 
                                    violations: List[Dict[str, Any]],
                                    request: SchedulingRequest) -> float:
        """Calculate overall optimization quality score."""
        if request.sessions_needed == 0:
            return 1.0
        
        # Completion score
        completion_score = len(sessions) / request.sessions_needed
        
        # Constraint satisfaction score
        if violations:
            avg_penalty = sum(v['penalty_score'] for v in violations) / len(violations)
            constraint_score = max(0, 1 - avg_penalty)
        else:
            constraint_score = 1.0
        
        # Distribution score (prefer evenly distributed sessions)
        if len(sessions) > 1:
            time_diffs = []
            sorted_sessions = sorted(sessions, key=lambda s: s.scheduled_datetime)
            for i in range(1, len(sorted_sessions)):
                diff = (sorted_sessions[i].scheduled_datetime - sorted_sessions[i-1].scheduled_datetime).days
                time_diffs.append(diff)
            
            # Ideal spacing is 2-3 days
            ideal_spacing = 2.5
            spacing_variance = np.var([abs(diff - ideal_spacing) for diff in time_diffs])
            distribution_score = max(0, 1 - (spacing_variance / 10))
        else:
            distribution_score = 1.0
        
        # Weighted overall score
        overall_score = (
            completion_score * 0.5 +
            constraint_score * 0.3 +
            distribution_score * 0.2
        )
        
        return min(max(overall_score, 0), 1)
    
    def _generate_scheduling_recommendations(self, sessions: List[TMSSession],
                                           mood_analysis: Dict[str, Any],
                                           scheduling_windows: Dict[str, Any],
                                           violations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate recommendations for improving scheduling."""
        recommendations = {}
        
        # Session frequency recommendations
        if len(sessions) > 1:
            time_gaps = []
            sorted_sessions = sorted(sessions, key=lambda s: s.scheduled_datetime)
            for i in range(1, len(sorted_sessions)):
                gap = (sorted_sessions[i].scheduled_datetime - sorted_sessions[i-1].scheduled_datetime).days
                time_gaps.append(gap)
            
            avg_gap = np.mean(time_gaps)
            if avg_gap > 5:
                recommendations['frequency'] = "Consider increasing session frequency"
            elif avg_gap < 1.5:
                recommendations['frequency'] = "Sessions may be too frequent"
        
        # Mood-based recommendations
        current_mood = mood_analysis.get('basic_stats', {}).get('mean', 0.5)
        trend = mood_analysis.get('trend_analysis', {}).get('trend_type', 'stable')
        
        if current_mood < 0.3 and trend == 'declining':
            recommendations['urgency'] = "High priority scheduling recommended due to declining mood"
        elif current_mood > 0.7 and trend == 'improving':
            recommendations['maintenance'] = "Consider maintenance scheduling pattern"
        
        # Constraint violation recommendations
        if violations:
            constraint_types = [v['constraint_type'] for v in violations]
            if 'MoodBasedConstraint' in constraint_types:
                recommendations['mood_intervention'] = "Additional mood support may be needed"
            if 'ResourceAvailabilityConstraint' in constraint_types:
                recommendations['resources'] = "Consider expanding resource availability"
        
        # Optimal timing recommendations
        optimal_windows = scheduling_windows.get('recommendations', {})
        if 'preferred_time_of_day' in optimal_windows:
            recommendations['timing'] = f"Schedule during {optimal_windows['preferred_time_of_day']} for optimal outcomes"
        
        return recommendations
    
    # Session management methods
    def get_participant_schedule(self, participant_id: str, 
                               start_date: datetime, end_date: datetime) -> List[TMSSession]:
        """Get scheduled sessions for a participant."""
        participant_sessions = []
        for session in self.sessions.values():
            if (session.participant_id == participant_id and
                start_date <= session.scheduled_datetime <= end_date):
                participant_sessions.append(session)
        
        return sorted(participant_sessions, key=lambda s: s.scheduled_datetime)
    
    def update_session_status(self, session_id: str, new_status: SessionStatus, notes: str = ""):
        """Update the status of a session."""
        if session_id in self.sessions:
            self.sessions[session_id].update_status(new_status, notes)
            logger.info(f"Updated session {session_id} status to {new_status}")
        else:
            logger.warning(f"Session not found: {session_id}")
    
    def reschedule_session(self, session_id: str, new_datetime: datetime) -> bool:
        """Reschedule a session to a new time."""
        if session_id not in self.sessions:
            return False
        
        session = self.sessions[session_id]
        old_datetime = session.scheduled_datetime
        
        # Check if new time is available
        available_resources = self._find_available_resources(
            new_datetime, session.duration_minutes
        )
        
        if not available_resources:
            logger.warning(f"No resources available for rescheduling to {new_datetime}")
            return False
        
        # Update session
        session.scheduled_datetime = new_datetime
        session.assigned_resources = available_resources
        session.update_status(SessionStatus.RESCHEDULED, 
                            f"Rescheduled from {old_datetime} to {new_datetime}")
        
        logger.info(f"Successfully rescheduled session {session_id}")
        return True
    
    def get_resource_utilization(self, resource_id: str, 
                               start_date: datetime, end_date: datetime) -> Dict[str, Any]:
        """Calculate resource utilization statistics."""
        resource = self.resources.get(resource_id)
        if not resource:
            return {}
        
        # Get sessions using this resource
        resource_sessions = [
            session for session in self.sessions.values()
            if (resource_id in session.assigned_resources.values() and
                start_date <= session.scheduled_datetime <= end_date)
        ]
        
        # Calculate utilization
        total_hours = 0
        busy_hours = 0
        
        current_date = start_date.date()
        while current_date <= end_date.date():
            day_of_week = current_date.weekday()
            if day_of_week in resource.availability_hours:
                for start_time, end_time in resource.availability_hours[day_of_week]:
                    duration = datetime.combine(current_date, end_time) - datetime.combine(current_date, start_time)
                    total_hours += duration.total_seconds() / 3600
            current_date += timedelta(days=1)
        
        busy_hours = sum(session.duration_minutes / 60 for session in resource_sessions)
        utilization_rate = (busy_hours / total_hours) if total_hours > 0 else 0
        
        return {
            'resource_id': resource_id,
            'total_available_hours': total_hours,
            'scheduled_hours': busy_hours,
            'utilization_rate': utilization_rate,
            'session_count': len(resource_sessions),
            'period_start': start_date,
            'period_end': end_date
        }


def create_sample_scheduling_data(data_dir: Path):
    """Create sample participants and resources for testing."""
    
    # Sample participants
    participants = [
        {
            'participant_id': 'P001',
            'name': 'John Doe',
            'protocol_type': 'depression_treatment',
            'sessions_per_week': 3,
            'session_duration_minutes': 30,
            'preferred_times': [[1, '09:00:00', '12:00:00'], [3, '14:00:00', '17:00:00']],
            'priority': 'standard',
            'mood_based_scheduling': True
        },
        {
            'participant_id': 'P002',
            'name': 'Jane Smith',
            'protocol_type': 'anxiety_treatment',
            'sessions_per_week': 2,
            'session_duration_minutes': 45,
            'preferred_times': [[0, '10:00:00', '15:00:00'], [2, '10:00:00', '15:00:00'], [4, '10:00:00', '15:00:00']],
            'priority': 'high',
            'mood_based_scheduling': True
        }
    ]
    
    # Sample resources
    resources = [
        {
            'resource_id': 'TMS001',
            'resource_type': 'tms_machine',
            'name': 'TMS Machine Alpha',
            'availability_hours': {
                '0': [['08:00:00', '18:00:00']],
                '1': [['08:00:00', '18:00:00']],
                '2': [['08:00:00', '18:00:00']],
                '3': [['08:00:00', '18:00:00']],
                '4': [['08:00:00', '18:00:00']]
            },
            'capabilities': ['standard_tms', 'intensive_tms'],
            'location': 'Room A'
        },
        {
            'resource_id': 'ROOM001',
            'resource_type': 'treatment_room',
            'name': 'Treatment Room A',
            'availability_hours': {
                '0': [['08:00:00', '18:00:00']],
                '1': [['08:00:00', '18:00:00']],
                '2': [['08:00:00', '18:00:00']],
                '3': [['08:00:00', '18:00:00']],
                '4': [['08:00:00', '18:00:00']]
            },
            'location': 'Building 1, Floor 2'
        },
        {
            'resource_id': 'DOC001',
            'resource_type': 'clinician',
            'name': 'Dr. Smith',
            'availability_hours': {
                '0': [['09:00:00', '17:00:00']],
                '1': [['09:00:00', '17:00:00']],
                '2': [['09:00:00', '17:00:00']],
                '3': [['09:00:00', '17:00:00']],
                '4': [['09:00:00', '17:00:00']]
            },
            'capabilities': ['tms_therapy', 'assessment', 'consultation']
        }
    ]
    
    # Save to files
    data_dir.mkdir(exist_ok=True)
    
    with open(data_dir / 'participants.json', 'w') as f:
        json.dump(participants, f, indent=2)
    
    with open(data_dir / 'resources.json', 'w') as f:
        json.dump(resources, f, indent=2)
    
    logger.info(f"Sample scheduling data created in {data_dir}")


# Utility functions for scheduling analysis
def analyze_scheduling_patterns(sessions: List[TMSSession]) -> Dict[str, Any]:
    """Analyze patterns in scheduled sessions."""
    if not sessions:
        return {}
    
    # Time of day analysis
    hours = [s.scheduled_datetime.hour for s in sessions]
    
    # Day of week analysis
    days = [s.scheduled_datetime.weekday() for s in sessions]
    
    # Session type distribution
    types = [s.session_type.value for s in sessions]
    
    return {
        'total_sessions': len(sessions),
        'peak_hours': {
            'most_common': int(max(set(hours), key=hours.count)),
            'distribution': {hour: hours.count(hour) for hour in set(hours)}
        },
        'day_distribution': {
            'monday': days.count(0),
            'tuesday': days.count(1),
            'wednesday': days.count(2),
            'thursday': days.count(3),
            'friday': days.count(4),
            'saturday': days.count(5),
            'sunday': days.count(6)
        },
        'session_types': {session_type: types.count(session_type) for session_type in set(types)},
        'average_sessions_per_day': len(sessions) / max(1, len(set(s.scheduled_datetime.date() for s in sessions)))
    }