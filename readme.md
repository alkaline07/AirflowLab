# Airflow MLOps Clustering Pipeline

This project implements a machine learning clustering pipeline using Apache Airflow in WSL (Windows Subsystem for Linux).

## Project Structure
```
airflow/
├── dags/
│   ├── airflow_lab.py          # Main clustering DAG
│   ├── model_evaluation_dag.py  # Model evaluation DAG
│   ├── src/
│   │   ├── __init__.py
│   │   └── lab.py              # Core ML functions
│   └── data/
│       ├── file.csv            # Training data
│       └── test.csv            # Test data
├── model/                       # Saved models directory
├── reports/                     # Evaluation reports directory
└── logs/                        # Airflow logs
```

## Setup Instructions

### 1. Install WSL2 on Windows

1. Open PowerShell as Administrator and run:
```powershell
   wsl --install
```

2. Restart your computer when prompted

3. Set up Ubuntu user account when prompted

4. Update WSL packages:
```bash
   sudo apt update && sudo apt upgrade -y
```

### 2. Install Python and Dependencies
```bash
# Install Python and pip
sudo apt install python3 python3-pip python3-venv -y

# Install additional system dependencies
sudo apt install build-essential libssl-dev libffi-dev python3-dev -y
```

### 3. Create Project Directory
```bash
# Create project directory
mkdir -p ~/projects/mlops
cd ~/projects/mlops
```

### 4. Copy Airflow Files from Windows
```bash
# Copy only the necessary Airflow files from your Windows project
# Replace /mnt/c/Users/YourUsername/... with your actual path

# Copy DAG files
cp /mnt/c/Users/YourUsername/YourProject/airflow_lab.py .
cp /mnt/c/Users/YourUsername/YourProject/lab.py .
cp /mnt/c/Users/YourUsername/YourProject/model_evaluation_dag.py .

# Copy data files
cp /mnt/c/Users/YourUsername/YourProject/data/*.csv .

# Copy the setup script
cp /mnt/c/Users/YourUsername/YourProject/setup_airflow.sh .
```


### 5. Copy Project Files to Airflow Directory
```bash
# Copy DAG files
cp airflow_lab.py $AIRFLOW_HOME/dags/
cp model_evaluation_dag.py $AIRFLOW_HOME/dags/
cp lab.py $AIRFLOW_HOME/dags/src/

# Copy data files to dags/data directory
cp *.csv $AIRFLOW_HOME/dags/data/
```

### 6. Configure Airflow (Optional)

To enable pickle support for XCom:
```bash
# Edit airflow.cfg
nano $AIRFLOW_HOME/airflow.cfg

# Find [core] section and add:
enable_xcom_pickling = True
```

### 7. Start Airflow

#### Option A: Run in separate terminals

Terminal 1:
```bash
source venv/bin/activate
airflow webserver --port 8080
```

Terminal 2:
```bash
source venv/bin/activate
airflow scheduler
```

### 8. Access Airflow UI

1. Open browser and navigate to: http://localhost:8080
2. Login with:
   - Username: admin
   - Password: admin

## Running the DAGs

1. In Airflow UI, you should see two DAGs:
   - `Airflow_Lab1` - Main clustering pipeline
   - `Model_Evaluation_Pipeline` - Model evaluation and reporting

2. Toggle the DAG switch to "On"

3. Click on the DAG name and trigger manually using the "▶" button

## File Organization

### Required Files
```
project_directory/
├── airflow_lab.py              # Main DAG file
├── model_evaluation_dag.py     # Evaluation DAG file
├── lab.py                      # ML functions
├── setup_airflow.sh           # Setup script
├── file.csv                   # Training data
└── test.csv                   # Test data
```

### After Setup
```
~/airflow/
├── dags/
│   ├── airflow_lab.py
│   ├── model_evaluation_dag.py
│   ├── src/
│   │   ├── __init__.py
│   │   └── lab.py
│   └── data/
│       ├── file.csv
│       └── test.csv
├── model/                     # Created by pipeline
├── reports/                   # Created by pipeline
└── airflow.cfg               # Configuration file
```

## File Transfer Between Windows and WSL
```bash
# Windows to WSL
cp /mnt/c/Users/YourUsername/path/to/file ~/destination/

# WSL to Windows
cp ~/source/file /mnt/c/Users/YourUsername/path/to/destination/
```

## Troubleshooting

### Check for import errors
```bash
airflow dags list-import-errors
```

### Check if DAGs are detected
```bash
airflow dags list
```

### View logs
```bash
tail -f $AIRFLOW_HOME/logs/scheduler/latest/*.log
```

### Kill all Airflow processes
```bash
pkill -f airflow
```

### Reset Airflow (clean start)
```bash
# Stop all processes
pkill -f airflow

# Remove database
rm $AIRFLOW_HOME/airflow.db

# Reinitialize
airflow db init

# Recreate admin user
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin
```

## Environment Variables

The project uses the following environment variable:
- `AIRFLOW_HOME`: Airflow home directory (default: ~/airflow)

## Requirements

- Python 3.8+
- Apache Airflow 2.7.3
- pandas
- scikit-learn
- kneed
- matplotlib
- numpy

## Notes

- Data files are stored in `dags/data/` for easy access
- The project uses base64 encoding for XCom communication
- Models are saved in pickle format in the `model/` directory
- Reports are generated in JSON format in the `reports/` directory
- Default admin credentials should be changed in production

## Common Issues and Solutions

1. **Port 8080 already in use**
```bash
   # Check what's using the port
   sudo lsof -i :8080
   
   # Kill the process or use different port
   airflow webserver --port 8081
```

2. **DAG not appearing in UI**
   - Check import errors: `airflow dags list-import-errors`
   - Ensure scheduler is running
   - Check file permissions

3. **XCom serialization error**
   - Enable pickle support in airflow.cfg
   - Or use the base64 encoding approach (already implemented)