import sys
import pyspark.sql.functions as F
from pyspark.sql.window import Window

from spark_utils import (
    get_spark_session,
    read_geo_data,
    read_events_data,
    get_geo_columns,
    calculate_distance,
    filter_min_distance,
    write_output
)


def main():
    """Метод для построения витрины данных в разрезе гео-зон."""

    # Входные параметры
    path_to_geo_events = sys.argv[1]
    path_to_geo_city = sys.argv[2]
    output_base_path = sys.argv[3]

    # Создаем подключение.
    spark = get_spark_session()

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
    df = filter_min_distance(df, 'event')
    df = df.select('event', 'event_type', 'zone_id')

    # Рассчитываем месяц и неделю расчета.
    df = df.withColumn('month', F.trunc('event.datetime', 'month'))
    df = df.withColumn('week', F.trunc('event.datetime', 'week'))

    # Фильтруем события по типу подписки.
    df_subscription = df.filter(F.col('event_type') == 'subscription')
    df_reaction = df.filter(df['event_type'] == 'reaction')
    df_message = df.filter(df['event_type'] == 'message')

    # Определяем первое событие для каждого пользователя.
    window_spec = Window.partitionBy('event.message_from')\
                        .orderBy('event.datetime')
    df_with_first_event = df.withColumn(
        'is_first_event',
        F.row_number().over(window_spec)
    )
    df_first_events = df_with_first_event.filter(F.col('is_first_event') == 1)

    # Группируем по городу, месяцу и неделе.
    df_subscription_grouped = df_subscription.groupBy('zone_id', 'month', 'week')\
                                             .agg(F.count('*').alias('week_subscription'))
    df_reaction_grouped = df_reaction.groupBy('zone_id', 'month', 'week')\
                                     .agg(F.count('*').alias('week_reaction'))
    df_message_grouped = df_message.groupBy('zone_id', 'month', 'week')\
                                   .agg(F.count('*').alias('week_message'))

    # Подсчитываем уникальные, первые события пользователей.
    df_user_grouped = df_first_events.groupBy('zone_id', 'month', 'week')\
                                     .agg(F.countDistinct('event.message_from').alias('week_user'))

    # Суммируем подписки за месяц.
    df_subscription_grouped = df_subscription_grouped.withColumn(
        'month_subscription',
        F.sum('week_subscription').over(Window.partitionBy('zone_id', 'month'))
    )
    df_reaction_grouped = df_reaction_grouped.withColumn(
        'month_reaction',
        F.sum('week_reaction').over(Window.partitionBy('zone_id', 'month'))
    )
    df_message_grouped = df_message_grouped.withColumn(
        'month_message',
        F.sum('week_message').over(Window.partitionBy('zone_id', 'month'))
    )
    df_user_grouped = df_user_grouped.withColumn(
        'month_user',
        F.sum('week_user').over(Window.partitionBy('zone_id', 'month'))
    )

    # Присоединяем результы витрины.
    df_mart = df_subscription_grouped.join(
        df_reaction_grouped,
        on=['zone_id', 'month', 'week'],
        how='left'
    )
    df_mart = df_mart.join(
        df_message_grouped,
        on=['zone_id', 'month', 'week'],
        how='left'
    )
    df_mart = df_mart.join(
        df_user_grouped,
        on=['zone_id', 'month', 'week'],
        how='left'
    )
    df_mart = df_mart.select(
        'month',
        'week',
        'zone_id',
        'week_message',
        'week_reaction',
        'week_subscription',
        'week_user',
        'month_message',
        'month_reaction',
        'month_subscription',
        'month_user'
    )

    # Запись результата.
    write_output(df_mart, output_base_path)


if __name__ == "__main__":
    main()
