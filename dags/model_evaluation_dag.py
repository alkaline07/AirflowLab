from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from src.lab import (
    data_quality_check,
    generate_cluster_summary,
    evaluate_model_performance,
    save_evaluation_report
)

# Define default arguments
default_args = {
    'owner': 'data_team',
    'start_date': datetime(2025, 1, 15),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'depends_on_past': False,
}

# Create DAG
dag = DAG(
    'Model_Evaluation_Pipeline',
    default_args=default_args,
    description='Evaluates the clustering model and generates reports',
    schedule_interval='@daily',  # Run daily
    catchup=False,
)

# Task 1: Check data quality
data_quality_task = PythonOperator(
    task_id='check_data_quality',
    python_callable=data_quality_check,
    dag=dag,
)

# Task 2: Generate cluster summary
cluster_summary_task = PythonOperator(
    task_id='generate_cluster_summary',
    python_callable=generate_cluster_summary,
    dag=dag,
)

# Task 3: Evaluate model performance
model_evaluation_task = PythonOperator(
    task_id='evaluate_model_performance',
    python_callable=evaluate_model_performance,
    op_kwargs={'n_clusters': 10},
    dag=dag,
)

# Task 4: Save evaluation report
save_report_task = PythonOperator(
    task_id='save_evaluation_report',
    python_callable=save_evaluation_report,
    op_args=[
        "{{ task_instance.xcom_pull(task_ids='check_data_quality') }}",
        "{{ task_instance.xcom_pull(task_ids='generate_cluster_summary') }}",
        "{{ task_instance.xcom_pull(task_ids='evaluate_model_performance') }}"
    ],
    dag=dag,
)

# Set dependencies - all tasks can run in parallel, then save report
[data_quality_task, cluster_summary_task, model_evaluation_task] >> save_report_task

if __name__ == "__main__":
    dag.cli()