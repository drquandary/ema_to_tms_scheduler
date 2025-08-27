"""Configuration for EMA-to-TMS Scheduler Application.

This module contains all configuration settings for the EMA-to-TMS scheduling
system, including database connections, API keys, scheduling parameters,
and system-wide defaults.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import time, timedelta

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
APP_DIR = PROJECT_ROOT / "app"
LOGS_DIR = PROJECT_ROOT / "logs"
UPLOADS_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"

# Application settings
APP_NAME = "EMA-to-TMS Scheduler"
APP_VERSION = "1.0.0"
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
TIMEZONE = os.getenv("TIMEZONE", "UTC")

# Security settings
SECRET_KEY = os.getenv("SECRET_KEY", "ema-tms-scheduler-dev-key-change-in-production")
API_KEY_HEADER = "X-API-Key"
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24

# Database settings
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'ema_tms_scheduler.db'}")
DATABASE_POOL_SIZE = int(os.getenv("DATABASE_POOL_SIZE", "10"))
DATABASE_MAX_OVERFLOW = int(os.getenv("DATABASE_MAX_OVERFLOW", "20"))

# Redis settings (for caching and background tasks)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

# EMA Processing Configuration
@dataclass
class EMAConfig:
    """Configuration for EMA data processing."""
    
    # Data validation settings
    min_mood_scale: int = 0
    max_mood_scale: int = 10
    required_fields: List[str] = field(default_factory=lambda: [
        'participant_id', 'timestamp', 'response_type', 'value'
    ])
    
    # Data quality thresholds
    min_responses_per_day: int = 1
    max_responses_per_day: int = 10
    data_quality_threshold: float = 0.7
    
    # REDCap integration settings
    redcap_api_url: str = os.getenv("REDCAP_API_URL", "")
    redcap_api_key: str = os.getenv("REDCAP_API_KEY", "")
    redcap_timeout_seconds: int = 30
    
    # Mobile app API settings
    mobile_app_api_url: str = os.getenv("MOBILE_APP_API_URL", "")
    mobile_app_api_key: str = os.getenv("MOBILE_APP_API_KEY", "")
    
    # File upload settings
    max_file_size_mb: int = 50
    allowed_file_extensions: List[str] = field(default_factory=lambda: ['.csv', '.json', '.xlsx'])
    
    # Processing settings
    batch_size: int = 1000
    parallel_processing: bool = True
    max_workers: int = 4


# TMS Scheduling Configuration
@dataclass
class TMSSchedulingConfig:
    """Configuration for TMS scheduling system."""
    
    # Default scheduling parameters
    default_session_duration_minutes: int = 30
    default_sessions_per_week: int = 3
    default_treatment_weeks: int = 6
    
    # Scheduling windows
    clinic_open_time: time = time(8, 0)  # 8:00 AM
    clinic_close_time: time = time(18, 0)  # 6:00 PM
    clinic_days: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])  # Monday-Friday
    
    # Buffer times
    setup_buffer_minutes: int = 15
    cleanup_buffer_minutes: int = 15
    between_sessions_minutes: int = 10
    
    # Optimization settings
    max_optimization_iterations: int = 1000
    scheduling_timeout_seconds: int = 300
    mood_weight_factor: float = 0.4
    availability_weight_factor: float = 0.3
    resource_weight_factor: float = 0.3
    
    # Constraint settings
    min_hours_between_sessions: int = 24
    max_sessions_per_day: int = 8
    max_consecutive_days: int = 5
    required_rest_days: int = 2  # per week
    
    # Resource limits
    max_tms_machines: int = 3
    max_treatment_rooms: int = 5
    max_clinicians: int = 10
    
    # Notification settings
    reminder_hours_before: List[int] = field(default_factory=lambda: [24, 2])
    confirmation_required_hours: int = 48
    cancellation_notice_hours: int = 24


# Mood Analysis Configuration
@dataclass
class MoodAnalysisConfig:
    """Configuration for mood pattern analysis."""
    
    # Analysis parameters
    min_data_points: int = 7
    trend_window_days: int = 14
    prediction_horizon_days: int = 30
    confidence_threshold: float = 0.7
    
    # Pattern detection
    volatility_threshold: float = 0.3
    trend_significance: float = 0.05  # p-value threshold
    cyclical_detection_enabled: bool = True
    anomaly_detection_enabled: bool = True
    
    # Machine learning settings
    model_retrain_days: int = 30
    cross_validation_folds: int = 5
    feature_importance_threshold: float = 0.05
    
    # Severity classifications
    severe_mood_threshold: float = 0.3
    moderate_mood_threshold: float = 0.5
    mild_mood_threshold: float = 0.7
    
    # Intervention thresholds
    urgent_intervention_threshold: float = 0.2
    high_priority_threshold: float = 0.3
    monitoring_increase_threshold: float = 0.4


# Calendar Integration Configuration
@dataclass
class CalendarConfig:
    """Configuration for calendar integration."""
    
    # Google Calendar settings
    google_calendar_enabled: bool = os.getenv("GOOGLE_CALENDAR_ENABLED", "false").lower() == "true"
    google_client_id: str = os.getenv("GOOGLE_CLIENT_ID", "")
    google_client_secret: str = os.getenv("GOOGLE_CLIENT_SECRET", "")
    google_calendar_id: str = os.getenv("GOOGLE_CALENDAR_ID", "primary")
    
    # Outlook/Exchange settings
    outlook_enabled: bool = os.getenv("OUTLOOK_ENABLED", "false").lower() == "true"
    exchange_server: str = os.getenv("EXCHANGE_SERVER", "")
    exchange_username: str = os.getenv("EXCHANGE_USERNAME", "")
    exchange_password: str = os.getenv("EXCHANGE_PASSWORD", "")
    
    # Sync settings
    auto_sync_enabled: bool = True
    sync_interval_minutes: int = 15
    conflict_resolution: str = "manual"  # "manual", "auto_reschedule", "cancel"
    
    # Event settings
    default_reminder_minutes: List[int] = field(default_factory=lambda: [15, 60])
    include_location: bool = True
    include_participant_details: bool = False  # Privacy setting
    event_color: str = "#4285F4"  # Blue
    
    # Webhook settings
    webhook_enabled: bool = False
    webhook_url: str = os.getenv("CALENDAR_WEBHOOK_URL", "")
    webhook_secret: str = os.getenv("CALENDAR_WEBHOOK_SECRET", "")


# Notification Configuration
@dataclass
class NotificationConfig:
    """Configuration for notification system."""
    
    # Email settings
    email_enabled: bool = os.getenv("EMAIL_ENABLED", "false").lower() == "true"
    smtp_host: str = os.getenv("SMTP_HOST", "")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    smtp_username: str = os.getenv("SMTP_USERNAME", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    smtp_use_tls: bool = True
    
    # SMS settings
    sms_enabled: bool = os.getenv("SMS_ENABLED", "false").lower() == "true"
    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_phone_number: str = os.getenv("TWILIO_PHONE_NUMBER", "")
    
    # Push notification settings
    push_enabled: bool = os.getenv("PUSH_ENABLED", "false").lower() == "true"
    firebase_project_id: str = os.getenv("FIREBASE_PROJECT_ID", "")
    firebase_private_key: str = os.getenv("FIREBASE_PRIVATE_KEY", "")
    
    # Notification timing
    business_hours_start: time = time(9, 0)
    business_hours_end: time = time(17, 0)
    quiet_hours_start: time = time(22, 0)
    quiet_hours_end: time = time(8, 0)
    
    # Template settings
    template_directory: Path = PROJECT_ROOT / "templates" / "notifications"
    default_language: str = "en"
    support_multilingual: bool = False


# Monitoring and Logging Configuration
@dataclass
class MonitoringConfig:
    """Configuration for system monitoring and logging."""
    
    # Logging settings
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file_max_size: int = 10 * 1024 * 1024  # 10MB
    log_file_backup_count: int = 5
    
    # Performance monitoring
    enable_metrics: bool = True
    metrics_port: int = int(os.getenv("METRICS_PORT", "9090"))
    slow_query_threshold_ms: int = 1000
    
    # Health check settings
    health_check_interval: int = 60
    component_timeout: int = 30
    
    # Error tracking
    sentry_enabled: bool = os.getenv("SENTRY_ENABLED", "false").lower() == "true"
    sentry_dsn: str = os.getenv("SENTRY_DSN", "")
    
    # Audit logging
    audit_enabled: bool = True
    audit_retention_days: int = 90
    sensitive_field_masking: bool = True


# Security Configuration
@dataclass
class SecurityConfig:
    """Configuration for application security."""
    
    # Authentication
    auth_enabled: bool = os.getenv("AUTH_ENABLED", "true").lower() == "true"
    session_timeout_minutes: int = 480  # 8 hours
    max_login_attempts: int = 5
    lockout_duration_minutes: int = 15
    
    # API Security
    rate_limit_requests_per_minute: int = 60
    api_key_required: bool = os.getenv("API_KEY_REQUIRED", "false").lower() == "true"
    cors_allowed_origins: List[str] = field(default_factory=lambda: ["*"])
    
    # Data encryption
    encrypt_sensitive_data: bool = True
    encryption_algorithm: str = "AES-256"
    
    # HIPAA compliance settings
    hipaa_compliant: bool = True
    audit_all_access: bool = True
    data_retention_days: int = 2555  # 7 years
    anonymization_enabled: bool = True


# Initialize configuration instances
EMA_CONFIG = EMAConfig()
TMS_SCHEDULING_CONFIG = TMSSchedulingConfig()
MOOD_ANALYSIS_CONFIG = MoodAnalysisConfig()
CALENDAR_CONFIG = CalendarConfig()
NOTIFICATION_CONFIG = NotificationConfig()
MONITORING_CONFIG = MonitoringConfig()
SECURITY_CONFIG = SecurityConfig()

# File paths
SAMPLE_DATA_FILE = DATA_DIR / "sample_data.csv"
EMA_DATA_PATTERN = DATA_DIR / "ema_data_*.csv"
PARTICIPANTS_FILE = DATA_DIR / "participants.json"
RESOURCES_FILE = DATA_DIR / "resources.json"
SESSIONS_FILE = DATA_DIR / "sessions.json"

# Ensure directories exist
for directory in [DATA_DIR, LOGS_DIR, UPLOADS_DIR, CACHE_DIR]:
    directory.mkdir(exist_ok=True, parents=True)

# Environment-specific overrides
if DEBUG:
    # Development settings
    TMS_SCHEDULING_CONFIG.scheduling_timeout_seconds = 60
    MOOD_ANALYSIS_CONFIG.min_data_points = 3
    MONITORING_CONFIG.log_level = "DEBUG"
    SECURITY_CONFIG.rate_limit_requests_per_minute = 1000


def get_config_summary() -> Dict:
    """Get a summary of current configuration settings."""
    return {
        "app": {
            "name": APP_NAME,
            "version": APP_VERSION,
            "debug": DEBUG,
            "timezone": TIMEZONE
        },
        "directories": {
            "project_root": str(PROJECT_ROOT),
            "data_dir": str(DATA_DIR),
            "logs_dir": str(LOGS_DIR),
            "uploads_dir": str(UPLOADS_DIR)
        },
        "components": {
            "ema_processing": {
                "redcap_enabled": bool(EMA_CONFIG.redcap_api_url),
                "mobile_app_enabled": bool(EMA_CONFIG.mobile_app_api_url),
                "max_file_size_mb": EMA_CONFIG.max_file_size_mb
            },
            "scheduling": {
                "clinic_hours": f"{TMS_SCHEDULING_CONFIG.clinic_open_time} - {TMS_SCHEDULING_CONFIG.clinic_close_time}",
                "max_sessions_per_day": TMS_SCHEDULING_CONFIG.max_sessions_per_day,
                "default_duration": TMS_SCHEDULING_CONFIG.default_session_duration_minutes
            },
            "calendar": {
                "google_enabled": CALENDAR_CONFIG.google_calendar_enabled,
                "outlook_enabled": CALENDAR_CONFIG.outlook_enabled,
                "auto_sync": CALENDAR_CONFIG.auto_sync_enabled
            },
            "notifications": {
                "email_enabled": NOTIFICATION_CONFIG.email_enabled,
                "sms_enabled": NOTIFICATION_CONFIG.sms_enabled,
                "push_enabled": NOTIFICATION_CONFIG.push_enabled
            }
        },
        "security": {
            "auth_enabled": SECURITY_CONFIG.auth_enabled,
            "hipaa_compliant": SECURITY_CONFIG.hipaa_compliant,
            "encryption_enabled": SECURITY_CONFIG.encrypt_sensitive_data
        }
    }


def validate_configuration() -> List[str]:
    """Validate configuration settings and return any issues."""
    issues = []
    
    # Check required directories
    if not DATA_DIR.exists():
        issues.append(f"Data directory does not exist: {DATA_DIR}")
    
    # Check database configuration
    if not DATABASE_URL:
        issues.append("DATABASE_URL not configured")
    
    # Check EMA integrations
    if EMA_CONFIG.redcap_api_url and not EMA_CONFIG.redcap_api_key:
        issues.append("REDCap API URL configured but API key missing")
    
    # Check calendar integrations
    if CALENDAR_CONFIG.google_calendar_enabled:
        if not CALENDAR_CONFIG.google_client_id or not CALENDAR_CONFIG.google_client_secret:
            issues.append("Google Calendar enabled but credentials missing")
    
    # Check notification settings
    if NOTIFICATION_CONFIG.email_enabled:
        if not NOTIFICATION_CONFIG.smtp_host:
            issues.append("Email notifications enabled but SMTP host not configured")
    
    if NOTIFICATION_CONFIG.sms_enabled:
        if not NOTIFICATION_CONFIG.twilio_account_sid:
            issues.append("SMS notifications enabled but Twilio credentials missing")
    
    # Check security settings
    if SECURITY_CONFIG.auth_enabled and SECRET_KEY == "ema-tms-scheduler-dev-key-change-in-production":
        issues.append("Using default SECRET_KEY in production - please change!")
    
    return issues


def load_configuration_from_file(config_file: Path) -> bool:
    """Load additional configuration from JSON file."""
    if not config_file.exists():
        return False
    
    try:
        import json
        with open(config_file, 'r') as f:
            config_data = json.load(f)
        
        # Update configuration objects with file data
        # This would implement specific logic to merge configurations
        return True
        
    except Exception as e:
        print(f"Failed to load configuration from {config_file}: {e}")
        return False


# Export commonly used settings
__all__ = [
    'PROJECT_ROOT', 'DATA_DIR', 'APP_DIR', 'LOGS_DIR',
    'APP_NAME', 'APP_VERSION', 'DEBUG', 'HOST', 'PORT',
    'EMA_CONFIG', 'TMS_SCHEDULING_CONFIG', 'MOOD_ANALYSIS_CONFIG',
    'CALENDAR_CONFIG', 'NOTIFICATION_CONFIG', 'MONITORING_CONFIG', 'SECURITY_CONFIG',
    'get_config_summary', 'validate_configuration'
]
