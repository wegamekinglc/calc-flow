
CREATE TABLE calc_flow_mysql_finite_benchmark (
    id BIGINT UNSIGNED PRIMARY KEY,
    quantity BIGINT NULL,
    price DOUBLE NOT NULL,
    payload VARCHAR(1024) NOT NULL
) ENGINE=InnoDB
;

SET SESSION cte_max_recursion_depth = 16384;
INSERT INTO calc_flow_mysql_finite_benchmark (id, quantity, price, payload)
WITH RECURSIVE fixture (id) AS (
    SELECT 0 UNION ALL SELECT id + 1 FROM fixture WHERE id + 1 < 16384
)
SELECT id, IF(MOD(id, 4) = 2, NULL, MOD(id, 4)), id / 4.0,
       REPEAT('x', 896)
FROM fixture
;
