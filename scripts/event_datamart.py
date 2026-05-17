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
    calculate_local_time,
    write_output
)


def main():
    """Метод для построения витрины данных в разрезе пользователей."""

    # Входные параметры.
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

    # DataFrame для рассчета домашнего адреса.
    events_df_for_home_city = events_df.crossJoin(geo_cols)

    # Считаем дистанцию между координатами отправленного сообщения и координатами города.
    df = calculate_distance(df)
    df = df.select(
        'event',
        'event_type',
        'zone_id',
        'city',
        'distance'
    )
    df = filter_min_distance(
        df,
        'event',
        F.col('event.user').isNotNull()
    )

    # Определяем актуальный адрес.
    windowSpec = Window.partitionBy('event.user')\
                       .orderBy(F.desc('event.datetime'))
    df = df.withColumn('row_number', F.row_number().over(windowSpec))
    act_city_df = df.filter(df.row_number == 1)\
                    .select(
                        F.col('event.user').alias('user_id'),
                        F.col('city').alias('act_city')
                    )
    df = df.drop('row_number')

    # Определяем домашний адрес.
    # Подготовка DataFrame с информацией о пользователе, городе и времени события.
    user_city_events = events_df_for_home_city.select(
        F.col('event.message_from').alias('user_id'),
        F.col('city'),
        F.coalesce(
            F.col('event.datetime'),
            F.col('event.message_ts')).alias('date')
    )

    # Определяем окно для сортировки событий пользователя по времени.
    window_spec_user_ordered = Window.partitionBy('user_id').orderBy('date')

    # Находим предыдущий город для каждого события.
    user_city_events_with_prev = user_city_events.withColumn(
        'prev_city',
        F.lag('city').over(window_spec_user_ordered)
    )

    # Фильтруем строки, где город изменился, или это первое событие пользователя.
    # Эти строки обозначают начало нового, непрерывного пребывания в городе.
    boundary_events = user_city_events_with_prev.filter(
        (F.col('city') != F.col('prev_city')) | F.col('prev_city').isNull()
    ).select(
        'user_id',
        'city',
        'date'  # Время начала непрерывного пребывания в "city".
    )

    # Находим временную метку следующего граничного события, чтобы определить конец текущего пребывания.
    boundary_events_with_next = boundary_events.withColumn(
        'next_date',
        F.lead('date').over(window_spec_user_ordered)
    )

    # Рассчитываем продолжительность каждого непрерывного пребывания в днях.
    continuous_stays_df = boundary_events_with_next.filter(
        F.col('next_date').isNotNull()
    ).select(
        'user_id',
        'city',
        'date',  # Начало непрерывного пребывания.
        'next_date',  # Конец непрерывного пребывания.
        # Разница временных меток в секундах, делим на количество секунд в сутках.
        ((F.col('next_date').cast('long') - F.col('date').cast('long'))
         / (60 * 60 * 24)).alias('stay_duration_days')
    )

    # Фильтруем периоды, соответствующие требованию по минимальной продолжительности (27 дней).
    long_stays = continuous_stays_df.filter(F.col('stay_duration_days') >= 27)

    # Для каждого пользователя ранжируем эти длительные периоды по времени их завершения (next_date) по убыванию.
    window_spec_rank_long_stays = Window.partitionBy('user_id')\
                                        .orderBy(F.col('next_date').desc())
    ranked_long_stays = long_stays.withColumn(
        'rank',
        F.row_number().over(window_spec_rank_long_stays)
    )

    # Выбираем лучший (самый поздний) период для каждого пользователя как его домашний город.
    df_home_city = ranked_long_stays.filter(F.col('rank') == 1)\
                                    .select(
        'user_id',
        F.col('city').alias('home_city')
    )

    # Создаем витрину пользователей.
    users_mart_df = act_city_df.join(
        df_home_city,
        'user_id',
        'left'
    )

    # Вычисляем количество посещенных городов из списка городов в порядке посещения.
    window_spec2 = Window.partitionBy('event.user')\
                         .orderBy('event.datetime')
    df_with_window = df.withColumn(
        'lag_city',
        F.lag('city').over(window_spec2)
    )
    df_with_window = df_with_window.withColumn(
        'lead_city',
        F.lead('city').over(window_spec2)
    )
    df_border_cities = df_with_window.filter(
        (df_with_window['lag_city'] != df_with_window['city']) |
        (df_with_window['lead_city'] != df_with_window['city'])
    )
    df_travel_count = df_border_cities.groupBy(
        F.col('event.user').alias('user_id')
    ).agg(F.count('*').alias('travel_count'))

    df_travel_array = df_border_cities.groupBy(
        F.col('event.user').alias('user_id')
    ).agg(F.collect_list('city').alias('travel_array'))

    # Присоединяем столбцы df_travel_array и df_travel_count к итоговой витрине.
    users_mart_df = users_mart_df.join(df_travel_count, 'user_id', 'left')\
                                 .join(df_travel_array, 'user_id', 'left')

    # Вычисляем местное время для каждого пользователя.
    local_time_df = calculate_local_time(act_city_df, events_df, geo_df)

    # Добавляем местное время в итоговую витрину.
    users_mart_df = users_mart_df.join(local_time_df, 'user_id', 'left')

    # Запись результата.
    write_output(users_mart_df, output_base_path)


if __name__ == "__main__":
    main()
