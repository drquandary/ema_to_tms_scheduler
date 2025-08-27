# EMA to TMS Scheduler

## Overview
This scheduler imports ecological momentary assessment or heart rate variability data and proposes optimal windows for TMS sessions. It can export calendars and send alerts.

## Setup
Install dependencies using:

```bash
pip install -r requirements.txt
```

Run the development server with:

```bash
uvicorn app.main:app --reload
```

## Test Data
A sample dataset is provided in the `data` folder to help you get started with input formats. You can replace it with your own data.