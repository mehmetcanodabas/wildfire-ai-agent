import math
import sqlite3
import time

from pathlib import Path

from datetime import datetime, timezone, timedelta

from threading import RLock

from tempfile import TemporaryDirectory


ROOT_DIR = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    ROOT_DIR
    / "data"
    / ".cache"
    / "rate_limits.sqlite3"
)


MAX_REQUESTS_PER_MINUTE = 5

MAX_REQUESTS_PER_IP_PER_DAY = 50

MAX_GLOBAL_REQUESTS_PER_DAY = 100

MAX_CONCURRENT_REQUESTS = 3


class RateLimitExceeded(Exception):

    def __init__(
        self,
        message,
        retry_after,
        reason
    ):

        super().__init__(message)

        self.retry_after = max(
            1,
            int(retry_after)
        )

        self.reason = reason


class RateLimiter:

    def __init__(
        self,
        database_path=DATABASE_PATH,
        minute_limit=MAX_REQUESTS_PER_MINUTE,
        daily_ip_limit=MAX_REQUESTS_PER_IP_PER_DAY,
        daily_global_limit=MAX_GLOBAL_REQUESTS_PER_DAY,
        concurrent_limit=MAX_CONCURRENT_REQUESTS
    ):

        limits = [
            minute_limit,
            daily_ip_limit,
            daily_global_limit,
            concurrent_limit
        ]

        if any(limit < 1 for limit in limits):

            raise ValueError(
                "All rate limits must be positive."
            )

        self.database_path = Path(
            database_path
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.minute_limit = minute_limit

        self.daily_ip_limit = daily_ip_limit

        self.daily_global_limit = daily_global_limit

        self.concurrent_limit = concurrent_limit

        self.active_requests = 0

        self.lock = RLock()

        self.initialize_database()


    def connect(self):

        return sqlite3.connect(
            self.database_path,
            timeout=10
        )


    def initialize_database(self):

        connection = self.connect()

        try:

            with connection:

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS chat_requests (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        client_ip TEXT NOT NULL,
                        request_time REAL NOT NULL,
                        request_day TEXT NOT NULL
                    )
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS
                    idx_requests_ip_time
                    ON chat_requests (
                        client_ip,
                        request_time
                    )
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS
                    idx_requests_ip_day
                    ON chat_requests (
                        client_ip,
                        request_day
                    )
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS
                    idx_requests_day
                    ON chat_requests (
                        request_day
                    )
                """)

        finally:

            connection.close()


    def acquire(self, client_ip):

        if not isinstance(client_ip, str):

            raise TypeError(
                "Client IP must be a string."
            )

        client_ip = client_ip.strip()

        if not client_ip:

            raise ValueError(
                "Client IP cannot be empty."
            )

        with self.lock:

            if (
                self.active_requests
                >= self.concurrent_limit
            ):

                raise RateLimitExceeded(
                    message=(
                        "The analysis service is busy. "
                        "Please try again shortly."
                    ),
                    retry_after=5,
                    reason="concurrent_limit"
                )

            now = time.time()

            current_datetime = (
                datetime.fromtimestamp(
                    now,
                    timezone.utc
                )
            )

            current_day = (
                current_datetime.date().isoformat()
            )

            next_midnight = (
                current_datetime
                + timedelta(days=1)
            ).replace(
                hour=0,
                minute=0,
                second=0,
                microsecond=0
            )

            daily_retry_after = math.ceil(
                next_midnight.timestamp() - now
            )

            connection = self.connect()

            try:

                with connection:

                    connection.execute(
                        "BEGIN IMMEDIATE"
                    )

                    connection.execute("""
                        DELETE FROM chat_requests
                        WHERE request_time < ?
                    """, (
                        now - 172800,
                    ))

                    global_count = (
                        connection.execute("""
                            SELECT COUNT(*)
                            FROM chat_requests
                            WHERE request_day = ?
                        """, (
                            current_day,
                        )).fetchone()[0]
                    )

                    if (
                        global_count
                        >= self.daily_global_limit
                    ):

                        raise RateLimitExceeded(
                            message=(
                                "The application has reached "
                                "its daily usage limit. "
                                "Please try again tomorrow (UTC)."
                            ),
                            retry_after=daily_retry_after,
                            reason="daily_global_limit"
                        )

                    daily_ip_count = (
                        connection.execute("""
                            SELECT COUNT(*)
                            FROM chat_requests
                            WHERE client_ip = ?
                            AND request_day = ?
                        """, (
                            client_ip,
                            current_day
                        )).fetchone()[0]
                    )

                    if (
                        daily_ip_count
                        >= self.daily_ip_limit
                    ):

                        raise RateLimitExceeded(
                            message=(
                                "You have reached the daily "
                                "question limit. "
                                "Please try again tomorrow (UTC)."
                            ),
                            retry_after=daily_retry_after,
                            reason="daily_ip_limit"
                        )

                    minute_count, oldest_request = (
                        connection.execute("""
                            SELECT
                                COUNT(*),
                                MIN(request_time)
                            FROM chat_requests
                            WHERE client_ip = ?
                            AND request_time > ?
                        """, (
                            client_ip,
                            now - 60
                        )).fetchone()
                    )

                    if (
                        minute_count
                        >= self.minute_limit
                    ):

                        retry_after = math.ceil(
                            oldest_request + 60 - now
                        )

                        raise RateLimitExceeded(
                            message=(
                                "Too many questions in a "
                                "short period of time. "
                                "Please wait before trying again."
                            ),
                            retry_after=retry_after,
                            reason="minute_limit"
                        )

                    connection.execute("""
                        INSERT INTO chat_requests (
                            client_ip,
                            request_time,
                            request_day
                        )
                        VALUES (?, ?, ?)
                    """, (
                        client_ip,
                        now,
                        current_day
                    ))

            finally:

                connection.close()

            self.active_requests += 1


    def release(self):

        with self.lock:

            if self.active_requests > 0:

                self.active_requests -= 1


    def get_active_requests(self):

        with self.lock:

            return self.active_requests


    def get_usage(self, client_ip):

        now = time.time()

        current_day = (
            datetime.fromtimestamp(
                now,
                timezone.utc
            ).date().isoformat()
        )

        connection = self.connect()

        try:

            minute_count = (
                connection.execute("""
                    SELECT COUNT(*)
                    FROM chat_requests
                    WHERE client_ip = ?
                    AND request_time > ?
                """, (
                    client_ip,
                    now - 60
                )).fetchone()[0]
            )

            daily_ip_count = (
                connection.execute("""
                    SELECT COUNT(*)
                    FROM chat_requests
                    WHERE client_ip = ?
                    AND request_day = ?
                """, (
                    client_ip,
                    current_day
                )).fetchone()[0]
            )

            global_count = (
                connection.execute("""
                    SELECT COUNT(*)
                    FROM chat_requests
                    WHERE request_day = ?
                """, (
                    current_day,
                )).fetchone()[0]
            )

        finally:

            connection.close()

        return {
            "minute_requests": minute_count,

            "minute_limit": self.minute_limit,

            "daily_ip_requests": daily_ip_count,

            "daily_ip_limit": self.daily_ip_limit,

            "daily_global_requests": global_count,

            "daily_global_limit": self.daily_global_limit,

            "active_requests": self.get_active_requests(),

            "concurrent_limit": self.concurrent_limit,

            "remaining_daily_questions": max(
                0,
                self.daily_ip_limit - daily_ip_count
            )
        }


def verify_rejection(
    limiter,
    client_ip,
    expected_reason
):

    try:

        limiter.acquire(client_ip)

    except RateLimitExceeded as error:

        assert error.reason == expected_reason

        assert error.retry_after > 0

        print(
            "Rejection reason:",
            error.reason
        )

        print(
            "Retry after:",
            error.retry_after,
            "seconds"
        )

    else:

        limiter.release()

        raise AssertionError(
            f"Expected rejection: {expected_reason}"
        )


def main():

    print("Wildfire API Rate Limiter Test")

    with TemporaryDirectory() as temporary_directory:

        test_directory = Path(
            temporary_directory
        )

        client_a = "192.0.2.1"

        client_b = "192.0.2.2"

        print("\nMinute Limit Test")

        limiter = RateLimiter(
            database_path=(
                test_directory / "minute.sqlite3"
            ),
            minute_limit=5,
            daily_ip_limit=50,
            daily_global_limit=300,
            concurrent_limit=3
        )

        for index in range(5):

            limiter.acquire(client_a)

            limiter.release()

        verify_rejection(
            limiter,
            client_a,
            "minute_limit"
        )

        usage = limiter.get_usage(client_a)

        assert usage["minute_requests"] == 5

        assert usage["daily_ip_requests"] == 5

        print("Minute limit: PASSED")

        print("\nIP Isolation Test")

        limiter.acquire(client_b)

        limiter.release()

        usage_b = limiter.get_usage(client_b)

        assert usage_b["minute_requests"] == 1

        assert usage_b["daily_ip_requests"] == 1

        print("IP isolation: PASSED")

        print("\nDaily IP Limit Test")

        limiter = RateLimiter(
            database_path=(
                test_directory / "daily_ip.sqlite3"
            ),
            minute_limit=100,
            daily_ip_limit=50,
            daily_global_limit=300,
            concurrent_limit=3
        )

        for index in range(50):

            limiter.acquire(client_a)

            limiter.release()

        verify_rejection(
            limiter,
            client_a,
            "daily_ip_limit"
        )

        usage = limiter.get_usage(client_a)

        assert usage["daily_ip_requests"] == 50

        assert usage["remaining_daily_questions"] == 0

        print("Daily IP limit: PASSED")

        print("\nGlobal Daily Limit Test")

        limiter = RateLimiter(
            database_path=(
                test_directory / "global.sqlite3"
            ),
            minute_limit=100,
            daily_ip_limit=50,
            daily_global_limit=300,
            concurrent_limit=3
        )

        for client_index in range(1, 7):

            client_ip = (
                f"192.0.2.{client_index}"
            )

            for request_index in range(50):

                limiter.acquire(client_ip)

                limiter.release()

        verify_rejection(
            limiter,
            "192.0.2.7",
            "daily_global_limit"
        )

        usage = limiter.get_usage(client_a)

        assert usage["daily_global_requests"] == 300

        print("Global daily limit: PASSED")

        print("\nConcurrent Request Test")

        limiter = RateLimiter(
            database_path=(
                test_directory / "concurrent.sqlite3"
            ),
            minute_limit=5,
            daily_ip_limit=50,
            daily_global_limit=300,
            concurrent_limit=3
        )

        limiter.acquire(client_a)

        limiter.acquire(client_b)

        limiter.acquire("192.0.2.3")

        assert limiter.get_active_requests() == 3

        verify_rejection(
            limiter,
            "192.0.2.4",
            "concurrent_limit"
        )

        limiter.release()

        assert limiter.get_active_requests() == 2

        limiter.acquire("192.0.2.4")

        assert limiter.get_active_requests() == 3

        limiter.release()

        limiter.release()

        limiter.release()

        assert limiter.get_active_requests() == 0

        print("Concurrent request limit: PASSED")

        print("Request slot release: PASSED")

        print("\nPersistent Usage Test")

        persistent_database = (
            test_directory / "persistent.sqlite3"
        )

        first_limiter = RateLimiter(
            database_path=persistent_database
        )

        first_limiter.acquire(client_a)

        first_limiter.release()

        second_limiter = RateLimiter(
            database_path=persistent_database
        )

        usage = second_limiter.get_usage(
            client_a
        )

        assert usage["daily_ip_requests"] == 1

        assert usage["minute_requests"] == 1

        assert usage["daily_global_requests"] == 1

        assert usage["remaining_daily_questions"] == 49

        print("Persistent usage tracking: PASSED")

    print("\nRate Limiter Test Summary")

    print(
        "Rate limiter verification: PASSED"
    )

    print(
        "No LLM API calls performed."
    )


if __name__ == "__main__":
    main()
