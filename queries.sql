-- Q01 table counts
SELECT 'establishments' AS table_name,COUNT(*) AS n FROM establishments
UNION ALL SELECT 'inspections',COUNT(*) FROM inspections
UNION ALL SELECT 'violations',COUNT(*) FROM violations
UNION ALL SELECT 'violation_codes',COUNT(*) FROM violation_codes;
-- Q02 worst initial scores
SELECT inspection_id,est_id,score AS initial_score FROM inspections
WHERE inspection_type LIKE '%initial%' ORDER BY score DESC LIMIT 20;
-- Q03 grades by visit type
SELECT DISTINCT inspection_type,grade FROM inspections ORDER BY inspection_type,grade;
-- Q04 closure visits
SELECT inspection_id,est_id,inspection_date FROM inspections
WHERE LOWER(action) LIKE '%closed by doh%' ORDER BY day_no DESC LIMIT 20;
-- Q05 cuisine with at least 30 initial scores
SELECT e.cuisine,COUNT(i.score) AS n,AVG(i.score) AS mean_score
FROM inspections i INNER JOIN establishments e ON i.est_id=e.est_id
WHERE i.inspection_type LIKE '%initial%'
GROUP BY e.cuisine HAVING COUNT(i.score)>=30 ORDER BY mean_score DESC;
-- Q06 score bands by borough
SELECT e.borough,COUNT(*) AS n,
 SUM(CASE WHEN i.score<=13 THEN 1 ELSE 0 END) AS a_count,
 SUM(CASE WHEN i.score BETWEEN 14 AND 27 THEN 1 ELSE 0 END) AS b_count,
 SUM(CASE WHEN i.score>=28 THEN 1 ELSE 0 END) AS c_count,
 100.0*SUM(CASE WHEN i.score>=28 THEN 1 ELSE 0 END)/COUNT(*) AS c_pct
FROM inspections i JOIN establishments e ON i.est_id=e.est_id
WHERE i.inspection_type LIKE '%initial%' AND i.score IS NOT NULL GROUP BY e.borough;
-- Q07 monthly seasonality
SELECT month_no,COUNT(score) AS n,AVG(score) AS mean_score FROM inspections
WHERE inspection_type LIKE '%initial%' GROUP BY month_no ORDER BY month_no;
-- Q08 critical share by violation category
SELECT c.category,COUNT(*) AS n,
 100.0*SUM(CASE WHEN c.is_critical=1 THEN 1 ELSE 0 END)/COUNT(*) AS critical_pct
FROM violations v JOIN violation_codes c ON v.violation_code=c.violation_code
GROUP BY c.category ORDER BY critical_pct DESC;
-- Q09 matched four-table citations
SELECT i.inspection_id,e.borough,c.category,v.violation_code
FROM inspections i INNER JOIN establishments e ON i.est_id=e.est_id
INNER JOIN violations v ON i.inspection_id=v.inspection_id
INNER JOIN violation_codes c ON v.violation_code=c.violation_code LIMIT 20;
-- Q10 establishments without visits
SELECT e.est_id,e.borough FROM establishments e
LEFT JOIN inspections i ON e.est_id=i.est_id
WHERE i.inspection_id IS NULL;
-- Q11 establishments without 2025 initial visits
SELECT e.est_id,e.borough FROM inspections i RIGHT JOIN establishments e
ON i.est_id=e.est_id AND i.year_no=2025 AND i.inspection_type LIKE '%initial%'
WHERE i.inspection_id IS NULL;
-- Q12 fan-out counts citations and overcounts visits
SELECT COUNT(*) AS joined_rows FROM inspections i
JOIN violations v ON i.inspection_id=v.inspection_id;
-- Q13 distinct visits after fan-out
SELECT COUNT(DISTINCT i.inspection_id) AS visits_with_citations FROM inspections i
JOIN violations v ON i.inspection_id=v.inspection_id;
-- Q14 repeat C-level establishments
WITH poor AS (SELECT est_id,inspection_id FROM inspections
 WHERE inspection_type LIKE '%initial%' AND score>=28),
 repeats AS (SELECT est_id,COUNT(*) AS n FROM poor GROUP BY est_id HAVING COUNT(*)>=2)
SELECT e.borough,COUNT(*) AS establishments FROM repeats r
JOIN establishments e ON r.est_id=e.est_id GROUP BY e.borough;
-- Q15 repeat C-level watch list
WITH poor AS (SELECT est_id,COUNT(*) AS n FROM inspections
 WHERE inspection_type LIKE '%initial%' AND score>=28 GROUP BY est_id HAVING COUNT(*)>=2)
SELECT e.est_id,e.borough,p.n FROM poor p JOIN establishments e ON p.est_id=e.est_id
ORDER BY p.n DESC,e.est_id LIMIT 20;
-- Q16 worst per borough with at least two scored initial visits
WITH means AS (SELECT e.borough,i.est_id,AVG(i.score) AS mean_score,COUNT(i.score) AS n
 FROM inspections i JOIN establishments e ON i.est_id=e.est_id
 WHERE i.inspection_type LIKE '%initial%' GROUP BY e.borough,i.est_id HAVING COUNT(i.score)>=2),
 ranked AS (SELECT means.*,ROW_NUMBER() OVER (PARTITION BY borough ORDER BY mean_score DESC,est_id) AS rn FROM means)
SELECT * FROM ranked WHERE rn<=5 ORDER BY borough,rn;
-- Q17 rank and dense rank
SELECT est_id,score,RANK() OVER (ORDER BY score DESC) AS rank_no,
 DENSE_RANK() OVER (ORDER BY score DESC) AS dense_no
FROM inspections WHERE inspection_type LIKE '%initial%' AND score IS NOT NULL
ORDER BY score DESC,est_id LIMIT 30;
-- Q18 score quintiles
SELECT inspection_id,score,NTILE(5) OVER (ORDER BY score,inspection_id) AS quintile
FROM inspections WHERE inspection_type LIKE '%initial%' AND score IS NOT NULL
ORDER BY score,inspection_id LIMIT 30;
-- Q19 running count of visits
SELECT inspection_id,est_id,day_no,COUNT(*) OVER (PARTITION BY est_id ORDER BY day_no,inspection_id
 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_visits FROM inspections
ORDER BY est_id,day_no,inspection_id LIMIT 30;
-- Q20 change from previous visit
WITH x AS (SELECT inspection_id,est_id,day_no,score,LAG(score) OVER
 (PARTITION BY est_id ORDER BY day_no,inspection_id) AS prev_score FROM inspections)
SELECT inspection_id,est_id,score,prev_score,score-prev_score AS change_score FROM x
WHERE prev_score IS NOT NULL ORDER BY change_score DESC LIMIT 30;
-- Q21 priority top 20
WITH ordered AS (SELECT est_id,score,ROW_NUMBER() OVER
 (PARTITION BY est_id ORDER BY day_no DESC,inspection_id DESC) AS rn
 FROM inspections WHERE inspection_type LIKE '%initial%' AND score IS NOT NULL),
 recent AS (SELECT est_id,AVG(score) AS recent_mean FROM ordered WHERE rn<=2 GROUP BY est_id),
 closed AS (SELECT DISTINCT est_id FROM inspections WHERE LOWER(action) LIKE '%closed by doh%'),
 priority AS (SELECT r.est_id,r.recent_mean,CASE WHEN c.est_id IS NULL THEN 0 ELSE 10 END AS bonus
 FROM recent r LEFT JOIN closed c ON r.est_id=c.est_id),
 ranked AS (SELECT priority.*,ROW_NUMBER() OVER (ORDER BY recent_mean+bonus DESC,est_id) AS priority_rank
 FROM priority)
SELECT r.est_id,e.name,recent_mean,bonus,recent_mean+bonus AS priority_score,priority_rank
FROM ranked r JOIN establishments e ON r.est_id=e.est_id
WHERE priority_rank<=20 ORDER BY priority_rank;
-- Q22 scored initial count and mean
SELECT COUNT(*) AS n,AVG(score) AS mean_score FROM inspections WHERE inspection_type LIKE '%initial%';
-- Q23 follow-up gap among eligible poor initial visits
WITH eligible AS (
 SELECT inspection_id,est_id,day_no,score FROM inspections
 WHERE inspection_type LIKE '%initial%' AND day_no<=739556
 AND year_no BETWEEN 2022 AND 2025
), poor AS (SELECT * FROM eligible WHERE score>=14)
SELECT COUNT(*) AS poor_eligible,
 SUM(CASE WHEN EXISTS (SELECT 1 FROM inspections r WHERE r.est_id=p.est_id
 AND (r.inspection_type LIKE '%re-inspect%' OR r.inspection_type LIKE '%reinspect%'
 OR r.inspection_type LIKE '%revisit%')
 AND r.day_no BETWEEN p.day_no+1 AND p.day_no+60) THEN 1 ELSE 0 END) AS followed_up
FROM poor p;
