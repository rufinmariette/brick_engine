-- Compte de l'agent : lire deux tables, rien d'autre. À lancer une fois, en administrateur ; échoue si le compte existe.
-- docker compose exec -T db psql -U postgres -v ON_ERROR_STOP=1 -v mdp="${POSTGRES_LECTURE_PASSWORD:?variable vide}" < scripts/compte_lecture.sql
CREATE ROLE lego_lecture LOGIN PASSWORD :'mdp';
GRANT SELECT ON catalogue, pieces_nomic_nomcat_base TO lego_lecture;
-- Par défaut, tout compte peut créer des tables temporaires, donc remplir le disque.
REVOKE TEMPORARY ON DATABASE postgres FROM PUBLIC;
