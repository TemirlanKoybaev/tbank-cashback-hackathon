# Описание данных

Разделитель во всех файлах `;`, кодировка UTF-8. `month_index`: 1 — январь 2024, 12 — декабрь 2024, 13 — январь 2025, 21 — сентябрь 2025.

## users.csv

| Колонка | Описание |
|---|---|
| user_id | идентификатор клиента |
| gender | пол (`Female`, `Male`; встречаются другие написания) |
| birth_year, birth_month | год и месяц рождения |
| age_at_window_end | возраст на конец 2025 года |
| retirement_age | пенсионный возраст клиента |
| home_city, region | город проживания и регион (в `home_city` встречаются опечатки) |
| income_rub_year | годовой доход, рубли (бывают пропуски) |
| income_kind | `wage` или `pension` |
| total_debt_rub | общий долг, рубли |
| num_cards | число карт |
| employment_type | `employed`, `self_employed`, `pensioner`, `student`, `unemployed` |
| education_level | `secondary`, `vocational`, `bachelor`, `master_plus` (пропуски, опечатки) |
| marital_status | `single`, `married`, `divorced`, `widowed` (пропуски, опечатки) |
| children_under18 | число детей до 18 лет, 0–3 (пропуски) |
| household_size | размер домохозяйства |
| housing_type | `owned`, `mortgage`, `rent`, `with_parents` (пропуски) |
| has_dacha, has_car, has_pet | 0 или 1 (у `has_car` бывают пропуски) |
| client_since_year | год прихода клиента в банк |
| is_salary_client, salary_day | зарплатный клиент и день выплаты (0 для незарплатных) |
| has_deposit | есть вклад |
| segment | `mass`, `affluent`, `premium` |
| uses_app, push_opt_in | пользуется приложением и разрешил пуши |
| credit_score | кредитный рейтинг, 300–900 |

## cards.csv

`user_id`, `card_index`, `card_type` (`Debit`, `Credit`, `Prepaid`), `has_chip`, `credit_limit_rub` (только у кредитных), `open_ym` (месяц открытия, `ГГГГ-ММ`).

## transactions.csv

| Колонка | Описание |
|---|---|
| tx_id | идентификатор операции |
| user_id, card_index | клиент и карта |
| ts | время операции, `ГГГГ-ММ-ДД ЧЧ:ММ` |
| amount_rub | сумма, рубли; отрицательные — возвраты |
| channel | `Chip`, `NFC`, `Online` |
| merchant_id | идентификатор торговой точки |
| mcc | код вида деятельности |
| category_id | категория кэшбека, см. `mcc_catalog.csv` |
| merchant_city, region | город торговой точки (`ONLINE` для онлайн) и регион |
| error | ошибка операции, если была |

Суммы в месяцах 13–21 у клиентов с акцией в категории уже включают реакцию на кэшбек.

## client_month_category.csv

`user_id`, `month_index`, `category_id`, `n_tx` (число операций), `spend_rub` (сумма покупок), `refund_rub` (сумма возвратов по модулю).

## offers_log.csv

`user_id`, `month_index` (13–21), `category_id`, `rate_pct` (ставка кэшбека, %). Клиент-месяц без строк означает, что акции не было.

## categories.csv

`category_id`, `slug`, `name`, `eligible` (участвует ли в кэшбеке), `m_c` (ценность рубля оборота для банка, доля), `partner_share` (доля кэшбека, которую оплачивает партнёр), `r_max_pct` (максимальная ставка).

## mcc_catalog.csv

`mcc`, `mcc_description`, `category_id`.

## offer_rules.json

Ограничения на предложения, сетка ставок, определение бюджета, разметка месяцев.

## Порядок строк и особенности

- `transactions.csv` отсортирован по клиенту (`user_id`), затем по карте (`card_index`), затем по времени (`ts`). Сначала идут все операции клиента 0, потом клиента 1 и так далее. Для надёжности сортируйте по `ts` сами: 11 строк за 28.02.2025 могут стоять не по порядку.
- Клиент с `user_id = 199` в выданных операциях отсутствует (его покупки начинаются в период оценки). Для него есть анкета, но нет истории.
