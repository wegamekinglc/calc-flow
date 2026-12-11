CREATE USER 'cf_bounded'@'%' IDENTIFIED WITH caching_sha2_password BY 'bounded-fixture' REQUIRE SSL;
GRANT ALL ON calcflow.* TO 'cf_bounded'@'%';
GRANT REPLICATION SLAVE, REPLICATION CLIENT, SESSION_VARIABLES_ADMIN ON *.* TO 'cf_bounded'@'%';
