import os

from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from datetime import datetime


# Указываем пути до папок, где лежат Hadoop, Java, Python, Spark, и Yarn.
os.environ['HADOOP_CONF_DIR'] = '/etc/hadoop/conf'
os.environ['JAVA_HOME'] = '/usr'
os.environ['PYSPARK_DRIVER_PYTHON'] = '/usr/bin/python3'
os.environ['PYSPARK_PYTHON'] = '/usr/bin/python3'
os.environ['PYTHONPATH'] = '/usr/local/lib/python3.8'
os.environ['SPARK_HOME'] = '/usr/lib/spark'
os.environ['YARN_CONF_DIR'] = '/etc/hadoop/conf'

data_mart_names = ('event_datamart', 'geolayer_datamart', 'friends_datamart')

with DAG(
    'Data_Lake_ETL',
    start_date=datetime(2023, 10, 22),
    schedule_interval='* * * * *',
    catchup=False,
    tags=['Hadoop']
) as dag:

    for name in data_mart_names:
        datamart = SparkSubmitOperator(
            task_id=name,
            application=f'/src/{name}.py',
            conn_id='yarn_spark',
            application_args=[
                '/user/master/data/geo/events',
                '/user/stmax22/airflow/geo.csv',
                f'/user/stmax22/analytics/{name}'
            ],
            conf={
                'spark.driver.maxResultSize': '20g'
            },
            executor_cores=2,
            executor_memory='2g'
        )

    datamart
