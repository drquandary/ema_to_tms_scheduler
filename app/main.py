from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from contextlib import asynccontextmanager
import asyncio
from pathlib import Path
import pandas as pd

from .routes import router
from .config import PROJECT_ROOT, DATA_DIR
from .ema_processor import EMAProcessor, create_sample_ema_data
from .scheduler import TMSScheduler, create_sample_scheduling_data
from .calendar_integration import CalendarIntegrationManager, create_sample_calendar_config, CalendarProvider
from .mood_analyzer import MoodAnalyzer
from .common_utils.logging_config import get_logger

logger = get_logger(__name__)

# Global application state
app_state = {
    'ema_processor': None,
    'tms_scheduler': None,
    'calendar_manager': None,
    'mood_analyzer': None,
    'initialized': False
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    # Startup
    logger.info("Starting EMA-to-TMS Scheduler application...")
    
    # Initialize core components
    try:
        # Initialize EMA processor
        app_state['ema_processor'] = EMAProcessor(DATA_DIR)
        logger.info("EMA Processor initialized")
        
        # Initialize TMS scheduler
        app_state['tms_scheduler'] = TMSScheduler(DATA_DIR)
        logger.info("TMS Scheduler initialized")
        
        # Initialize calendar manager
        app_state['calendar_manager'] = CalendarIntegrationManager(DATA_DIR)
        
        # Create local calendar provider for development
        local_config = create_sample_calendar_config(CalendarProvider.LOCAL, DATA_DIR)
        await app_state['calendar_manager'].initialize_providers([local_config])
        logger.info("Calendar Integration Manager initialized")
        
        # Initialize mood analyzer
        app_state['mood_analyzer'] = MoodAnalyzer()
        logger.info("Mood Analyzer initialized")
        
        # Create sample data if directory is empty
        await _ensure_sample_data()
        
        app_state['initialized'] = True
        logger.info("EMA-to-TMS Scheduler application startup completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        app_state['initialized'] = False
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down EMA-to-TMS Scheduler application...")
    app_state.clear()


async def _ensure_sample_data():
    """Ensure sample data exists for testing and development."""
    try:
        # Create sample EMA data
        sample_ema_file = DATA_DIR / "ema_data_P001.csv"
        if not sample_ema_file.exists():
            from .ema_processor import create_sample_ema_data
            sample_df = create_sample_ema_data("P001", days=30)
            sample_df.to_csv(sample_ema_file, index=False)
            logger.info(f"Created sample EMA data: {sample_ema_file}")
        
        # Create sample scheduling data
        participants_file = DATA_DIR / "participants.json"
        if not participants_file.exists():
            create_sample_scheduling_data(DATA_DIR)
            logger.info("Created sample scheduling data")
        
        # Test calendar integration
        if app_state['calendar_manager']:
            await app_state['calendar_manager'].generate_calendar_report(
                start_date=pd.Timestamp.now() - pd.Timedelta(days=7),
                end_date=pd.Timestamp.now() + pd.Timedelta(days=7)
            )
            logger.info("Calendar integration tested successfully")
            
    except Exception as e:
        logger.warning(f"Failed to create sample data: {e}")


# Create FastAPI application with custom configuration
app = FastAPI(
    title="EMA-to-TMS Scheduler",
    description="""
    ## Ecological Momentary Assessment to TMS Scheduling System
    
    A comprehensive system for optimizing Transcranial Magnetic Stimulation (TMS) 
    session scheduling based on real-time Ecological Momentary Assessment (EMA) data,
    mood patterns, and participant preferences.
    
    ### Key Features:
    - **EMA Data Integration**: Process mood and symptom data from multiple sources
    - **Mood Pattern Analysis**: Advanced analytics for trend detection and prediction  
    - **Intelligent Scheduling**: AI-driven session optimization based on mood states
    - **Calendar Integration**: Seamless integration with Google Calendar, Outlook, and other systems
    - **Real-time Monitoring**: Continuous mood tracking and intervention triggers
    - **Resource Management**: Optimize equipment, room, and staff scheduling
    
    ### Use Cases:
    - Clinical research studies requiring optimized TMS scheduling
    - Treatment centers needing mood-based session timing
    - Research facilities managing complex scheduling constraints
    - Healthcare providers integrating EMA data into treatment protocols
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Add custom middleware for request logging
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests."""
    start_time = asyncio.get_event_loop().time()
    
    # Process request
    response = await call_next(request)
    
    # Log request details
    process_time = asyncio.get_event_loop().time() - start_time
    logger.info(
        f"Request: {request.method} {request.url.path} "
        f"Status: {response.status_code} "
        f"Duration: {process_time:.3f}s"
    )
    
    response.headers["X-Process-Time"] = str(process_time)
    return response

# Include API routes under /api
app.include_router(router, prefix='/api/v1', tags=['EMA-TMS Scheduling'])


@app.get('/', tags=['System'])
async def root():
    """Root endpoint providing system status and information."""
    return {
        'name': 'EMA-to-TMS Scheduler API',
        'version': '1.0.0',
        'status': 'active' if app_state['initialized'] else 'initializing',
        'description': 'Intelligent TMS scheduling based on EMA mood data',
        'features': [
            'EMA data processing and analysis',
            'Mood pattern recognition and prediction', 
            'Intelligent TMS session scheduling',
            'Calendar integration and synchronization',
            'Real-time mood monitoring and alerts',
            'Resource and constraint optimization'
        ],
        'endpoints': {
            'docs': '/docs',
            'api': '/api/v1',
            'health': '/api/v1/health'
        }
    }


@app.get('/health', tags=['System'])
async def health_check():
    """System health check endpoint."""
    health_status = {
        'status': 'healthy' if app_state['initialized'] else 'unhealthy',
        'timestamp': pd.Timestamp.now().isoformat(),
        'components': {
            'ema_processor': 'active' if app_state.get('ema_processor') else 'inactive',
            'tms_scheduler': 'active' if app_state.get('tms_scheduler') else 'inactive',
            'calendar_manager': 'active' if app_state.get('calendar_manager') else 'inactive',
            'mood_analyzer': 'active' if app_state.get('mood_analyzer') else 'inactive'
        },
        'data_directory': str(DATA_DIR),
        'data_directory_exists': DATA_DIR.exists()
    }
    
    return health_status


@app.get('/api/v1/system/status', tags=['System'])
async def system_status():
    """Detailed system status information."""
    if not app_state['initialized']:
        return {'error': 'System not fully initialized'}
    
    try:
        # Check EMA processor status
        ema_files = list(DATA_DIR.glob("ema_data_*.csv"))
        
        # Check scheduler status  
        participants_file = DATA_DIR / "participants.json"
        resources_file = DATA_DIR / "resources.json"
        
        # Check calendar status
        calendar_status = 'unknown'
        if app_state['calendar_manager']:
            try:
                report = await app_state['calendar_manager'].generate_calendar_report(
                    start_date=pd.Timestamp.now(),
                    end_date=pd.Timestamp.now() + pd.Timedelta(days=1)
                )
                calendar_status = 'active' if report else 'error'
            except Exception as e:
                calendar_status = f'error: {str(e)}'
        
        return {
            'system': {
                'initialized': app_state['initialized'],
                'uptime_seconds': 'unknown',  # Would track actual uptime
                'version': '1.0.0'
            },
            'ema_processor': {
                'status': 'active',
                'data_files_count': len(ema_files),
                'supported_sources': ['mobile_app', 'redcap', 'web_portal', 'csv_upload']
            },
            'scheduler': {
                'status': 'active', 
                'participants_configured': participants_file.exists(),
                'resources_configured': resources_file.exists(),
                'active_sessions': 0  # Would count from actual data
            },
            'calendar_integration': {
                'status': calendar_status,
                'providers_available': len(app_state['calendar_manager'].providers) if app_state['calendar_manager'] else 0,
                'sync_enabled': True
            },
            'mood_analyzer': {
                'status': 'active',
                'algorithms_available': ['trend_analysis', 'pattern_detection', 'prediction', 'clustering']
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting system status: {e}")
        return {'error': f'Failed to get system status: {str(e)}'}


# Make app state accessible to routes
def get_app_state():
    """Get application state for use in routes."""
    return app_state


# Export for external access
__all__ = ['app', 'get_app_state']
