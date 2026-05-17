import sys
import pyspark.sql.functions as F
from pyspark.sql.window import Window

from spark_utils import (
    get_spark_session,
    read_geo_data,
    read_events_data,
    get_geo_columns,
    calculate_distance,
    filter_min_distance_window,
    write_output
)


def main():
    """Метод для построения витрины данных для рекомендации друзей."""

    # Входные параметры.
    path_to_geo_events = sys.argv[1]
    path_to_geo_city = sys.argv[2]
    output_base_path = sys.argv[3]

    # Создаем подключение и добавляем настройку чтобы при join DataFrame самим с собой не возникала ошибка.
    spark = get_spark_session()
    spark.conf.set('spark.sql.analyzer.failAmbiguousSelfJoin', 'false')

    # Читаем csv-файл с координатами городов.
    geo_df = read_geo_data(spark, path_to_geo_city)

    # Читаем DataFrame с событиями и их координатами.
    events_df = read_events_data(spark, path_to_geo_events)

    # Получаем гео-колонки для join.
    geo_cols = get_geo_columns(geo_df)

    # Соединяем два датафрейма.
    df = events_df.crossJoin(geo_cols)

    # Считаем дистанцию между координатами отправленного сообщения и координатами города.
    df = calculate_distance(df)
    df = filter_min_distance_window(
        df,
        'event',
        F.col('event.message_from').isNotNull()
    )
    df = df.select(
        'event',
        'event_type',
        'zone_id',
        'city',
        'distance',
        'lat',
        'lon'
    )

    # Находим список пользователей, подписанных на один и тот же канал.
    same_channel_users = df.select(
        'event.subscription_channel',
        F.col('event.user').alias('user_left')
    ).filter(df.event.subscription_channel.isNotNull() &
             df.event.user.isNotNull())

    same_channel_users = same_channel_users.join(
        same_channel_users.select(
            'subscription_channel',
            F.col('user_left').alias('user_right')
        ),
        'subscription_channel'
    )
    same_channel_users = same_channel_users.filter(
        same_channel_users.user_left != same_channel_users.user_right
    )

    # Находим пользователей, которые уже переписывались друг с другом.
    interacted_users = df.groupBy('event.message_from', 'event.message_to')\
                         .count().filter(F.col('count') > 1) \
                         .select(F.col('message_from').alias('user_left'),
                                 F.col('message_to').alias('user_right'))

    # Убираем пользователей из списка.
    recommended_users = same_channel_users.join(
        interacted_users,
        (same_channel_users['user_left'].contains(interacted_users['user_left'])) &
        (same_channel_users['user_right'].contains(interacted_users['user_right'])),
        'leftanti'
    )

    # Находим пользователей, которые находятся на расстоянии 1 км друг от друга.
    window_spec = Window.partitionBy('event.user')\
                        .orderBy(F.col('event.datetime').desc())

    user_geo = df.withColumn('rank', F.row_number().over(window_spec))\
                 .filter(F.col('rank') == 1)\
                 .select('event.user', 'lat', 'lon')

    joined_df = recommended_users.join(
        user_geo.select(
            'user',
            F.col('lat').alias('ul_lat'),
            F.col('lon').alias('ul_lon')
        ),
        recommended_users.user_left == user_geo.user,
        'left'
    ).join(
        user_geo.select(
            'user',
            F.col('lat').alias('ur_lat'),
            F.col('lon').alias('ur_lon')
        ),
        recommended_users.user_right == user_geo.user,
        'left'
    )

    joined_df = calculate_distance(
        joined_df,
        lat_col='ul_lat',
        lon_col='ul_lon',
        lat_city_col='ur_lat',
        lon_city_col='ur_lon'
    )

    recommended_users = joined_df.select('user_left', 'user_right')\
                                 .filter(F.col('distance') <= 1)

    # Добавляем атрибуты в витрину.
    recommended_users = recommended_users.withColumn(
        'processed_dttm',
        F.current_timestamp()
    )

    user_zone = df.select('event.user', 'zone_id')
    recommended_users = recommended_users.join(
        user_zone,
        F.col('user_left') == F.col('user'),
        'left'
    ).drop('user')

    local_time_df = df.select(
        'zone_id',
        F.date_format('event.datetime', 'HH:mm:ss').alias('time_utc')
    )
    recommended_users = recommended_users.join(local_time_df, ['zone_id'])
    recommended_users = recommended_users.withColumn(
        'local_time',
        F.from_utc_timestamp(F.col('time_utc'), 'Australia/Sydney')
    ).drop('time_utc')

    # Запись результата.
    write_output(recommended_users, output_base_path)


if __name__ == "__main__":
    main()
