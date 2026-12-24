# Rework found midway

User: «Добавь в выгрузку отчёта поле `region` у клиента.»

The agent starts and finds that `region` is not stored: the export reads clients from `clients`, and region is derived from the address only in the web UI (`ui/format.ts`). It stops before going further:

> Поле `region` в базе не хранится — сейчас его вычисляет только веб-интерфейс из адреса. Есть два пути.
>
> **Рекомендую вынести вычисление региона в общий модуль на бэкенде и использовать его в выгрузке.** Это одна функция и тесты на неё, схема базы не меняется. Регион будет совпадать с тем, что видят операторы в интерфейсе.
>
> **Альтернатива — добавить колонку `region` в `clients` и миграцию с заполнением по 48 000 записям.** Это стоит делать, если регион нужен ещё в фильтрах или отчётах в SQL. Дороже: миграция, заполнение, обновление при смене адреса и проверка, что интерфейс показывает то же самое.
>
> Регион нужен только в выгрузке или где-то ещё планируется? От этого зависит выбор.

What the example shows: the agent stops when the scope turns out larger than the request implied, names what is affected and how much, recommends the smaller path, and asks for the one fact that would switch to the larger one.
