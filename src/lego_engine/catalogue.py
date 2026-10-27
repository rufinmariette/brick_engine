def search_parts(con, keyword, limit):
    results = con.execute(
        "SELECT part_num, name FROM parts WHERE UPPER(name) LIKE ? ORDER BY length(name), part_num LIMIT ?",
        [f"%{keyword.upper()}%", limit],
    )
    return results.fetchall()


def get_part(con, part_num):
    row = con.execute(
        "SELECT p.part_num, p.name, c.name FROM parts p "
        "LEFT JOIN part_categories c ON p.part_cat_id = c.id "
        "WHERE p.part_num = ?",
        [part_num],
    ).fetchone()
    if row is None:
        return None
    return {"part_num": row[0], "name": row[1], "category": row[2]}


def list_colors(con, transparent=None):
    query = "SELECT id, name, rgb, is_trans FROM colors"
    params = []
    if transparent is not None:
        query += " WHERE is_trans = ?"
        params.append(transparent)
    rows = con.execute(query + " ORDER BY id", params).fetchall()
    return [{"id": r[0], "name": r[1], "rgb": r[2], "is_trans": r[3]} for r in rows]


def list_colors_simple(con, transparent=None):
    query = "SELECT id, name, rgb, is_trans FROM colors"
    params = []
    if transparent is not None:
        query += " WHERE is_trans = ?"
        params.append(transparent)
    cursor = con.execute(query + " ORDER BY id", params)
    return {"columns": [col[0] for col in cursor.description], "rows": cursor.fetchall()}


def find_color(con, name, limit):
    query = "SELECT id, name, rgb, is_trans FROM colors WHERE UPPER(name) LIKE ? ORDER BY length(name), id LIMIT ?"
    params = [f"%{name.upper()}%", limit]
    rows = con.execute(query, params).fetchall()
    return [{"id": r[0], "name": r[1], "rgb": r[2], "is_trans": r[3]} for r in rows]
