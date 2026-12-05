-- Part A SQL queries for Tata Play subscriber data
-- Run against data/tataplay.db

-- Query 1: Revenue by plan (successful recharges only)
SELECT p.plan_name,
       COUNT(r.recharge_id) AS successful_recharges,
       SUM(r.amount) AS total_revenue_inr
FROM recharges r
JOIN subscribers s ON r.subscriber_id = s.subscriber_id
JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;

-- Query 2: Subscribers with no successful recharge
SELECT s.subscriber_id, s.name, s.city, s.plan_id
FROM subscribers s
LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Query 3: City ranking with RANK, DENSE_RANK and ROW_NUMBER
SELECT city,
       COUNT(*) AS subscriber_count,
       RANK() OVER (ORDER BY COUNT(*) DESC) AS city_rank,
       DENSE_RANK() OVER (ORDER BY COUNT(*) DESC) AS city_dense_rank,
       ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC) AS city_row_number
FROM subscribers
GROUP BY city
ORDER BY subscriber_count DESC, city;

-- Query 4: TP00010 running total of successful recharges
SELECT recharge_id, recharge_date, amount,
       SUM(amount) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
