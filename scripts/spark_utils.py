import logging
import pyspark.sql.functions as F
from pyspark.sql import SparkSession, Window


# Задаем формат лог-сообщений.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

EARTH_RADIUS_KM = 6371  # радиус Земли (км).


def get_spark_session():
    """Метод создаёт и возвращает SparkSession."""

    try:
        return SparkSession.builder\
                           .appName('Session_stmax22')\
                           .getOrCreate()

    except Exception as e:
        logging.error(f'Ошибка при создании SparkSession: {e}')
        raise


def change_dec_sep(df, column):
    """Метод заменяет ',' на '.' в колонке и приводит к типу float."""

    try:
        df = df.withColumn(column, F.regexp_replace(column, ',', '.'))
        df = df.withColumn(column, df[column].cast('float'))

        return df

    except Exception as e:
        logging.error(f'Ошибка при изменении разделителя в колонке {column}: {e}')
        raise


def read_geo_data(spark, path_to_geo_city):
    """Метод читает и подготавливает данные с координатами городов."""

    try:
        geo_df = spark.read.csv(
            path_to_geo_city,
            sep=';',
            header=True,
            inferSchema=True  # Автоматическое определение типов данных.
        )
        geo_df = change_dec_sep(geo_df, 'lat')
        geo_df = change_dec_sep(geo_df, 'lng')

        return geo_df

    except Exception as e:
        logging.error(f'Ошибка при чтении гео-данных из {path_to_geo_city}: {e}')
        raise


def read_events_data(spark, path_to_geo_events):
    """Метод читает данные с событиями и их координатами."""

    try:
        return spark.read.parquet(path_to_geo_events)

    except Exception as e:
        logging.error(f'Ошибка при чтении событий из {path_to_geo_events}: {e}')
        raise


def get_geo_columns(geo_df):
    """Метод выбирает и переименовывает гео-колонки для соединения."""

    try:
        return geo_df.select(
            F.col('id').alias('zone_id'),
            F.col('city'),
            F.col('lat').alias('lat_city'),
            F.col('lng').alias('lon_city')
        )

    except Exception as e:
        logging.error(f'Ошибка при выборе гео-колонок: {e}')
        raise


def calculate_distance(df, lat_col='lat', lon_col='lon',
                       lat_city_col='lat_city', lon_city_col='lon_city'):
    """Метод вычисляет расстояние между координатами события и координатами города."""

    try:
        return df.withColumn(
            'distance',
            F.lit(2) * F.lit(EARTH_RADIUS_KM) * F.asin(
                F.sqrt(
                    F.pow(F.sin((F.radians(F.col(lat_col)) - F.radians(F.col(lat_city_col))) / F.lit(2)), 2)
                    + F.cos(F.radians(F.col(lat_col))) * F.cos(F.radians(F.col(lat_city_col)))
                    * F.pow(F.sin((F.radians(F.col(lon_col)) - F.radians(F.col(lon_city_col))) / F.lit(2)), 2)
                )
            )
        )

    except Exception as e:
        logging.error(f'Ошибка при вычислении расстояния: {e}')
        raise


def filter_min_distance(df, group_col, extra_filter=None):
    """Метод оcтавляет только строки с минимальным расстоянием внутри каждой группы."""

    try:
        min_dist_df = df.select(group_col, 'distance')\
                        .groupBy(group_col)\
                        .agg(F.min('distance'))
        df = df.join(min_dist_df, group_col)

        if extra_filter is not None:
            df = df.filter(
                (F.col('distance') == F.col('min_distance')) & extra_filter
            )
        else:
            df = df.filter(F.col('distance') == F.col('min_distance'))

        return df

    except Exception as e:
        logging.error(f'Ошибка при фильтрации минимального расстояния по группе {group_col}: {e}')
        raise


def filter_min_distance_window(df, partition_col, filter_condition=None):
    """Метод оставляет только строки с минимальным расстоянием."""

    try:
        df = df.withColumn(
            'min_distance',
            F.min('distance').over(
                Window.partitionBy(partition_col).orderBy('distance')
            )
        )
        if filter_condition is not None:
            df = df.filter((F.col('distance') == F.col('min_distance')) &
                           filter_condition)
        else:
            df = df.filter(F.col('distance') == F.col('min_distance'))

        return df

    except Exception as e:
        logging.error(f'Ошибка при фильтрации минимального расстояния оконной функцией по {partition_col}: {e}')
        raise


def calculate_local_time(act_city_df, events_df, geo_df):
    """Метод вычисляет местное время пользователей на основе их города."""

    try:
        local_time_df = act_city_df.join(
            events_df.select(
                F.col('event.user').alias('user_id'),
                F.date_format('event.datetime', 'HH:mm:ss').alias('time_utc')
            ),
            'user_id',
            'left'
        )
        local_time_df = local_time_df.join(
            geo_df,
            local_time_df['act_city'] == geo_df['city'],
            'left'
        )
        local_time_df = local_time_df.withColumn(
            'local_time',
            F.from_utc_timestamp(F.col('time_utc'), 'Australia/Sydney')
        )

        return local_time_df.select('user_id', 'local_time')

    except Exception as e:
        logging.error(f'Ошибка при вычислении местного времени: {e}')
        raise


def write_output(df, output_path):
    """Метод записывает DataFrame в формате parquet."""

    try:
        df.write.mode('overwrite').parquet(output_path)

    except Exception as e:
        logging.error(f'Ошибка при записи результата в {output_path}: {e}')
        raise
