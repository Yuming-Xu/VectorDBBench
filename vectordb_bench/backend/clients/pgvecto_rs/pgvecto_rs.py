"""Wrapper around the Pgvecto.rs vector database over VectorDB"""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np
import psycopg
from pgvecto_rs.psycopg import register_vector
from psycopg import Connection, Cursor, sql
from time import perf_counter

from ..api import VectorDB
from .config import PgVectoRSConfig, PgVectoRSIndexConfig

from vectordb_bench.backend.filter import Filter, FilterOp

log = logging.getLogger(__name__)


class PgVectoRS(VectorDB):
    """Use psycopg instructions"""

    conn: psycopg.Connection[Any] | None = None
    cursor: psycopg.Cursor[Any] | None = None
    _search: sql.Composed
    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
    ]

    def __init__(
        self,
        dim: int,
        db_config: PgVectoRSConfig,
        db_case_config: PgVectoRSIndexConfig,
        collection_name: str = "PgVectoRSCollection",
        drop_old: bool = False,
        **kwargs,
    ):
        self.name = "PgVectorRS"
        self.db_config = db_config
        self.case_config = db_case_config
        self.table_name = collection_name
        self.dim = dim

        self._index_name = "pgvectors_index"
        self._primary_field = "id"
        self._vector_field = "embedding"

        # construct basic units
        self.conn, self.cursor = self._create_connection(**self.db_config)

        log.info(f"{self.name} config values: {self.db_config}\n{self.case_config}")
        if not any(
            (
                self.case_config.create_index_before_load,
                self.case_config.create_index_after_load,
            ),
        ):
            msg = (
                f"{self.name} config must create an index using create_index_before_load or create_index_after_load"
                f"{self.name} config values: {self.db_config}\n{self.case_config}"
            )
            log.error(msg)
            raise RuntimeError(msg)

        if drop_old:
            log.info(f"Pgvecto.rs client drop table : {self.table_name}")
            self._drop_index()
            self._drop_table()
            self._create_table(dim)
            if self.case_config.create_index_before_load:
                self._create_index()
        else:
            if self.case_config.rebuild_index:
                self._drop_index()
                self._create_index()
                self._prewarm_table()
            else:
                self._prewarm_table()

        self.cursor.close()
        self.conn.close()
        self.cursor = None
        self.conn = None

    @staticmethod
    def _create_connection(**kwargs) -> tuple[Connection, Cursor]:
        conn = psycopg.connect(**kwargs)

        # create vector extension
        conn.execute("CREATE EXTENSION IF NOT EXISTS vchord CASCADE")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("SET jit=false")
        conn.execute("SET effective_io_concurrency = 20")
        conn.execute("SET maintenance_io_concurrency = 20")
        conn.commit()
        register_vector(conn)

        conn.autocommit = False
        cursor = conn.cursor()

        assert conn is not None, "Connection is not initialized"
        assert cursor is not None, "Cursor is not initialized"

        return conn, cursor

    @contextmanager
    def init(self) -> Generator[None, None, None]:
        """
        Examples:
            >>> with self.init():
            >>>     self.insert_embeddings()
            >>>     self.search_embedding()
        """

        self.conn, self.cursor = self._create_connection(**self.db_config)

        # index configuration may have commands defined that we should set during each client session
        session_options = self.case_config.session_param()

        for key, val in session_options.items():
            command = sql.SQL("SET {setting_name} " + "= {val};").format(
                setting_name=sql.Identifier(key),
                val=val,
            )
            #log.info(command.as_string(self.cursor))
            self.cursor.execute(command)
        max_parallel_workers_plus = self.case_config.max_parallel_workers - 1
        max_parallel_workers_per_gather = self.case_config.max_parallel_workers
        self.cursor.execute(sql.SQL("SET max_parallel_workers TO {worker}").format(
                                    worker=max_parallel_workers_plus))
        self.cursor.execute(sql.SQL("SET max_parallel_workers_per_gather TO {worker}").format(
                                    worker=max_parallel_workers_per_gather))
        self.conn.commit()

        self._search = sql.Composed(
            [
                sql.SQL("SELECT id FROM public.{table_name} ORDER BY embedding ").format(
                    table_name=sql.Identifier(self.table_name),
                ),
                sql.SQL(self.case_config.search_param()["metric_fun_op"]),
                sql.SQL(" %s LIMIT %s::int")
            ],
        )

        try:
            yield
        finally:
            self.cursor.close()
            self.conn.close()
            self.cursor = None
            self.conn = None

    def _prewarm_table(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        log.info(f"{self.name} client prewarm table : {self.table_name}")

        self.cursor.execute(
            sql.SQL("SELECT vchordg_prewarm({index_name})").format(
                index_name=sql.Literal(self._index_name),
            ),
        )
        self.conn.commit()

    def _drop_table(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        log.info(f"{self.name} client drop table : {self.table_name}")

        self.cursor.execute(
            sql.SQL("DROP TABLE IF EXISTS public.{table_name}").format(
                table_name=sql.Identifier(self.table_name),
            ),
        )
        self.conn.commit()

    def optimize(self, data_size: int | None = None):
        self._post_insert()

    def need_normalize_cosine(self) -> bool:
        """Wheather this database need to normalize dataset to support COSINE"""
        return False
    
    def _post_insert(self):
        log.info(f"{self.name} post insert before optimize")
        if self.case_config.create_index_after_load:
            self._drop_index()
            self._create_index()

    def _drop_index(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        log.info(f"{self.name} client drop index : {self._index_name}")

        drop_index_sql = sql.SQL("DROP INDEX IF EXISTS {index_name}").format(
            index_name=sql.Identifier(self._index_name),
        )
        log.info(drop_index_sql.as_string(self.cursor))
        self.cursor.execute(drop_index_sql)
        self.conn.commit()

    def _create_index(self):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"
        index_param = self.case_config.index_param()

        index_create_sql = sql.SQL(
            """
            CREATE INDEX IF NOT EXISTS {index_name} ON public.{table_name}
            USING vchordg (embedding {embedding_metric}) WITH (options = {index_options})
            """,
        ).format(
            index_name=sql.Identifier(self._index_name),
            table_name=sql.Identifier(self.table_name),
            embedding_metric=sql.Identifier(index_param["metric"]),
            index_options=index_param["options"],
        )
        log.info(f"{self.name} client create index: {self._index_name}, sql: {index_create_sql.as_string()}")
        try:
            log.info(index_create_sql.as_string(self.cursor))
            start_time = perf_counter()
            self.cursor.execute(sql.SQL("SET maintenance_work_mem = '8GB'"))
            self.cursor.execute(sql.SQL("SET max_parallel_maintenance_workers TO {worker}").format(
                                        worker=self.case_config.max_parallel_workers))
            #self.cursor.execute(sql.SQL("SET max_parallel_workers TO {worker}").format(
            #                            worker=self.case_config.max_parallel_workers))
            self.cursor.execute(index_create_sql)
            self.conn.commit()
            log.info(f"Index build time: {perf_counter() - start_time:.2f}s")
        except Exception as e:
            log.warning(f"Failed to create pgvecto.rs index {self._index_name} at table {self.table_name} error: {e}")
            raise e from None

    def _create_table(self, dim: int):
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        table_create_sql = sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS public.{table_name}
            (id BIGINT PRIMARY KEY, embedding vector({dim}) STORAGE EXTERNAL)
            """,
        ).format(
            table_name=sql.Identifier(self.table_name),
            dim=dim,
        )
        try:
            # create table
            self.cursor.execute(table_create_sql)
            self.cursor.execute(sql.SQL(
                """
                ALTER TABLE  public.{table_name}
                SET (parallel_workers = {workers})
                """,
            ).format(
                table_name=sql.Identifier(self.table_name),
                workers=self.case_config.max_parallel_workers - 1,
            ))
            self.conn.commit()
        except Exception as e:
            log.warning(f"Failed to create pgvecto.rs table: {self.table_name} error: {e}")
            raise e from None
        
    def _format_vectors_for_insert(self, metadata: list[int], embeddings: list[list[float]]) -> str:
        """
        将metadata和embeddings转换为PostgreSQL INSERT语句的VALUES部分字符串
        格式: "(metadata[0], ARRAY[embeddings[0][0], embeddings[0][1], ...]),(metadata[1], ARRAY[...])"
        """
        # 使用zip将metadata和embeddings配对，然后构建每个元组字符串
        values_list = []
        for meta, emb in zip(metadata, embeddings):
            tuple_str = f"({meta}, '{emb}')"
            values_list.append(tuple_str)
        
        # 用逗号连接所有元组字符串
        return ",".join(values_list)

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        **kwargs: Any,
    ) -> tuple[int, Exception | None]:
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        try:
            metadata_arr = np.array(metadata)
            embeddings_arr = np.array(embeddings)

            #with self.cursor.copy(
            #    sql.SQL("COPY public.{table_name} FROM STDIN (FORMAT BINARY)").format(
            #        table_name=sql.Identifier(self.table_name),
            #    ),
            #) as copy:
            #    copy.set_types(["bigint", "vector"])
            #    for i, row in enumerate(metadata_arr):
            #        copy.write_row((row, embeddings_arr[i]))
            #self.conn.commit()

            # 准备批量参数
            values_str = self._format_vectors_for_insert(metadata, embeddings)
            insert_sql = sql.SQL("""
                INSERT INTO public.{table_name} (id, embedding)
                VALUES {val}
            """).format(
                table_name=sql.Identifier(self.table_name),
                val=sql.SQL(values_str)
            )
            
            # 执行批量INSERT
            self.cursor.execute(insert_sql, prepare=True, binary=True)
            self.conn.commit()

            if kwargs.get("last_batch"):
                self._post_insert()

            return len(metadata), None
        except Exception as e:
            log.warning(f"Failed to insert data into pgvecto.rs table ({self.table_name}), error: {e}")
            return 0, e
        
    def prepare_filter(self, filters: Filter):
        if filters.type == FilterOp.NonFilter:
            self.where_clause = ""
        elif filters.type == FilterOp.NumGE:
            self.where_clause = f"WHERE id >= {filters.int_value}"
        else:
            msg = f"Not support Filter for PgVector - {filters}"
            raise ValueError(msg)

        self._search = sql.Composed(
            [
                sql.SQL(
                    "SELECT id FROM public.{table_name} {where_clause} ORDER BY embedding ",
                ).format(table_name=sql.Identifier(self.table_name),
                         where_clause=sql.SQL(self.where_clause)),
                sql.SQL(self.case_config.search_param()["metric_fun_op"]),
                sql.SQL(" %s::vector LIMIT %s::int"),
            ],
        )

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        filters: dict | None = None,
        timeout: int | None = None,
    ) -> list[int]:
        assert self.conn is not None, "Connection is not initialized"
        assert self.cursor is not None, "Cursor is not initialized"

        log.debug(self._search.as_string(self.cursor))
        result = self.cursor.execute(self._search, (str(query), k), prepare=True, binary=True)

        return [int(i[0]) for i in result.fetchall()]

