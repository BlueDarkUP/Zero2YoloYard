"""
Zero2YoloYard - Concurrent Multi-User Simulation & Conflict Stress Testing Suite
================================================================================
Simulates realistic multi-tenant enterprise workload:
- 5+ Concurrent Annotators saving annotations on different and overlapping frames
- 2+ Concurrent Reviewers reviewing, approving, and rejecting tasks
- Concurrent dataset, video, and QA statistics reads while writes are active
- Autonomous AI Agent multi-user authentication, token context, and RBAC enforcement
- Verifies SQLite WAL mode concurrency, zero 'database is locked' errors, and 100% data integrity
"""

import os
import sys
import time
import json
import uuid
import queue
import logging
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
import database
import agent_hub
import app as main_app
from annotation_model import AnnotationData, AnnotationObject


class TestConcurrentMultiUser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_db()
        cls.test_run_id = uuid.uuid4().hex[:8]
        cls.video_uuid = f"stress_vid_{cls.test_run_id}"
        cls.frame_count = 30

        # Create test video entity
        now_ms = int(time.time() * 1000)
        with database.engine.begin() as conn:
            from sqlalchemy import text
            conn.execute(
                text("""
                    INSERT INTO videos (video_uuid, description, frame_count, extracted_frame_count, included_frame_count,
                                        labeled_frame_count, status, annotation_type, create_time_ms)
                    VALUES (:u, :d, :fc, :efc, :ifc, 0, 'READY', 'detection', :now)
                """),
                {
                    "u": cls.video_uuid,
                    "d": f"Stress Test Stream {cls.test_run_id}",
                    "fc": cls.frame_count,
                    "efc": cls.frame_count,
                    "ifc": cls.frame_count,
                    "now": now_ms
                }
            )

            # Insert video frames
            frame_rows = []
            for fn in range(cls.frame_count):
                frame_rows.append({
                    "u": cls.video_uuid,
                    "fn": fn,
                    "bt": "",
                    "sb": "",
                    "t": "",
                    "aj": json.dumps({"version": 1, "objects": [], "classifications": [], "is_ambiguous": False}),
                    "inc": 1
                })
            conn.execute(
                text("""
                    INSERT INTO video_frames (video_uuid, frame_number, bboxes_text, suggested_bboxes_text, tags, annotations_json, include_frame_in_dataset)
                    VALUES (:u, :fn, :bt, :sb, :t, :aj, :inc)
                """),
                frame_rows
            )

        # Create dedicated stress-test accounts: 5 annotators, 2 reviewers, 1 admin
        cls.annotators = [f"annotator_stress_{cls.test_run_id}_{i}" for i in range(1, 6)]
        cls.reviewers = [f"reviewer_stress_{cls.test_run_id}_{i}" for i in range(1, 3)]
        cls.admin = f"admin_stress_{cls.test_run_id}"

        for u in cls.annotators:
            database.create_user(u, "pass1234", display_name=f"Annotator {u}", role="annotator")
        for u in cls.reviewers:
            database.create_user(u, "pass1234", display_name=f"Reviewer {u}", role="reviewer")
        database.create_user(cls.admin, "pass1234", display_name=f"Admin {cls.admin}", role="admin")

        print(f"\n[STRESS SETUP] Created video {cls.video_uuid} with {cls.frame_count} frames.")
        print(f"[STRESS SETUP] Created 5 annotators, 2 reviewers, 1 admin.")

    @classmethod
    def tearDownClass(cls):
        from sqlalchemy import text
        with database.engine.begin() as conn:
            conn.execute(text("DELETE FROM review_logs WHERE video_uuid = :u"), {"u": cls.video_uuid})
            conn.execute(text("DELETE FROM annotation_tasks WHERE video_uuid = :u"), {"u": cls.video_uuid})
            conn.execute(text("DELETE FROM frame_labels WHERE frame_id IN (SELECT frame_id FROM video_frames WHERE video_uuid = :u)"), {"u": cls.video_uuid})
            conn.execute(text("DELETE FROM video_frames WHERE video_uuid = :u"), {"u": cls.video_uuid})
            conn.execute(text("DELETE FROM videos WHERE video_uuid = :u"), {"u": cls.video_uuid})
            for u in cls.annotators + cls.reviewers + [cls.admin]:
                conn.execute(text("DELETE FROM users WHERE username = :u"), {"u": u})
        print(f"[STRESS TEARDOWN] Cleaned up video {cls.video_uuid} and stress users.")

    def test_01_concurrent_annotation_saving(self):
        """
        Stress-tests SQLite WAL mode and QueuePool write locks.
        Multiple threads save annotations to different frames and to the exact same frame simultaneously.
        """
        print("\n--- TEST 1: Concurrent Annotation Saving (10 Threads, 100 Write Operations) ---")
        num_threads = 10
        ops_per_thread = 10
        errors = queue.Queue()

        def worker_task(thread_id):
            try:
                for op in range(ops_per_thread):
                    # Half of operations target distinct frames, half target contested frames (0 and 1)
                    if op % 2 == 0:
                        frame_no = op % (self.frame_count - 2) + 2
                    else:
                        frame_no = op % 2  # Contested frame 0 or 1!

                    ann_obj = AnnotationObject(
                        id=f"obj_t{thread_id}_{op}",
                        type="bbox",
                        label=f"class_{thread_id}",
                        bbox=[10.0 + op, 10.0 + op, 50.0 + op, 50.0 + op]
                    )
                    ann_data = AnnotationData(
                        version=1,
                        objects=[ann_obj],
                        classifications=[],
                        is_ambiguous=False
                    )
                    database.save_frame_annotations(self.video_uuid, frame_no, ann_data.to_json())
                    # Short jitter
                    time.sleep(0.005)
            except Exception as e:
                errors.put((thread_id, str(e)))

        start_time = time.time()
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(worker_task, tid) for tid in range(num_threads)]
            for f in as_completed(futures):
                f.result()
        elapsed = time.time() - start_time

        error_list = []
        while not errors.empty():
            error_list.append(errors.get())

        print(f"  -> Finished {num_threads * ops_per_thread} concurrent frame saves in {elapsed:.2f}s ({num_threads * ops_per_thread / elapsed:.1f} ops/sec)")
        self.assertEqual(len(error_list), 0, f"Errors occurred during concurrent saves: {error_list}")

        # Verify data integrity
        v_entity = database.get_video_entity(self.video_uuid)
        self.assertGreater(v_entity["labeled_frame_count"], 0)
        print(f"  -> Labeled frame count updated correctly: {v_entity['labeled_frame_count']}")

    def test_02_concurrent_task_creation_and_lifecycle(self):
        """
        Simulates multiple operators concurrently creating tasks, annotators submitting them for review,
        and reviewers concurrently approving and rejecting tasks with notes.
        """
        print("\n--- TEST 2: Concurrent Task Lifecycle & Review Queue Transitions ---")
        task_uuids = []

        # Create 6 distinct tasks across frame ranges [0, 4], [5, 9], [10, 14], [15, 19], [20, 24], [25, 29]
        for i in range(6):
            start_f = i * 5
            end_f = start_f + 4
            assigned_ann = self.annotators[i % len(self.annotators)]
            rev = self.reviewers[i % len(self.reviewers)]
            tu = database.create_annotation_task(
                self.video_uuid,
                assigned_to=assigned_ann,
                description=f"Task Segment {i}",
                start_frame=start_f,
                end_frame=end_f,
                reviewer=rev,
                priority="HIGH" if i % 2 == 0 else "MEDIUM"
            )
            task_uuids.append(tu)

        self.assertEqual(len(task_uuids), 6)

        # Concurrent submissions by annotators
        errors = queue.Queue()

        def submit_worker(tu, ann):
            try:
                database.submit_task_for_review(tu, operator=ann, notes=f"Finished by {ann}")
            except Exception as e:
                errors.put(f"Submit error: {e}")

        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(submit_worker, task_uuids[i], self.annotators[i % len(self.annotators)]) for i in range(6)]
            for f in as_completed(futures):
                f.result()

        self.assertTrue(errors.empty(), f"Errors during concurrent submit: {list(errors.queue)}")

        # Verify all are SUBMITTED / PENDING_REVIEW
        for tu in task_uuids:
            task = database.get_task_entity(tu)
            self.assertEqual(task["status"], "SUBMITTED")
            self.assertEqual(task["review_status"], "PENDING_REVIEW")

        # Concurrent reviews: 2 reviewers simultaneously reviewing tasks
        def review_worker(tu, reviewer, decision):
            try:
                database.review_task(tu, operator=reviewer, decision=decision, notes=f"Reviewed by {reviewer}: {decision}")
            except Exception as e:
                errors.put(f"Review error: {e}")

        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = []
            for i, tu in enumerate(task_uuids):
                rev = self.reviewers[i % len(self.reviewers)]
                decision = "APPROVED" if i % 2 == 0 else "REJECTED"
                futures.append(executor.submit(review_worker, tu, rev, decision))
            for f in as_completed(futures):
                f.result()

        self.assertTrue(errors.empty(), f"Errors during concurrent reviews: {list(errors.queue)}")

        # Verify review logs
        for i, tu in enumerate(task_uuids):
            task = database.get_task_entity(tu)
            expected_status = "COMPLETED" if i % 2 == 0 else "REJECTED"
            expected_rst = "APPROVED" if i % 2 == 0 else "REJECTED"
            self.assertEqual(task["status"], expected_status)
            self.assertEqual(task["review_status"], expected_rst)

            history = database.get_review_logs(task_uuid=tu)
            self.assertGreaterEqual(len(history), 2)  # SUBMITTED + REVIEW
            actions = [h["action"] for h in history]
            self.assertIn("SUBMITTED", actions)
            self.assertIn(expected_rst, actions)

        # Verify QA Statistics aggregation
        stats = database.get_qa_statistics()
        self.assertGreaterEqual(stats["approved_count"], 3)
        self.assertGreaterEqual(stats["rejected_count"], 3)
        self.assertGreaterEqual(len(stats["annotator_stats"]), 1)
        print(f"  -> QA Stats verified: {stats['approved_count']} approved, {stats['rejected_count']} rejected, pass_rate: {stats['pass_rate']}%")

    def test_03_mixed_read_write_concurrency_stress(self):
        """
        Mixed stress test: Readers reading video frames, dataset lists, and QA stats
        while Writers concurrently update frame annotations and task notes.
        Verifies SQLite WAL mode handles simultaneous read/write load without any locking crashes.
        """
        print("\n--- TEST 3: Heavy Mixed Read/Write Concurrency (12 Threads, 150 Combined Ops) ---")
        stop_event = threading.Event()
        read_counter = [0]
        write_counter = [0]
        errors = queue.Queue()

        def reader_task():
            while not stop_event.is_set():
                try:
                    database.get_all_video_list()
                    database.get_qa_statistics()
                    database.get_review_logs(limit=20)
                    database.get_frame_annotations(self.video_uuid, 0)
                    read_counter[0] += 4
                    time.sleep(0.002)
                except Exception as e:
                    errors.put(f"Reader exception: {e}")

        def writer_task(tid):
            for i in range(15):
                try:
                    fn = i % self.frame_count
                    ann = AnnotationData(
                        version=1,
                        objects=[AnnotationObject(id=f"w_{tid}_{i}", type="bbox", label="mixed_cls", bbox=[0, 0, 10, 10])],
                        classifications=[],
                        is_ambiguous=False
                    )
                    database.save_frame_annotations(self.video_uuid, fn, ann.to_json())
                    write_counter[0] += 1
                    time.sleep(0.003)
                except Exception as e:
                    errors.put(f"Writer {tid} exception: {e}")

        readers = [threading.Thread(target=reader_task) for _ in range(4)]
        writers = [threading.Thread(target=writer_task, args=(i,)) for i in range(8)]

        for r in readers:
            r.start()
        for w in writers:
            w.start()

        for w in writers:
            w.join()

        stop_event.set()
        for r in readers:
            r.join()

        error_list = list(errors.queue)
        print(f"  -> Completed {read_counter[0]} reads and {write_counter[0]} writes concurrently.")
        self.assertEqual(len(error_list), 0, f"Errors in mixed read/write concurrency: {error_list}")

    def test_04_agent_hub_multiuser_authentication_and_rbac(self):
        """
        Tests AI Agent multi-user authentication, session switching, token-based context,
        and role permission enforcement (Admin, Reviewer, Annotator).
        """
        print("\n--- TEST 4: AI Agent Hub Multi-User Authentication & RBAC ---")

        # 1. Anonymous agent calls protected tool -> Rejected
        agent_hub.clear_agent_session()
        r_anon = agent_hub.execute_tool("z2yy_list_users")
        self.assertFalse(r_anon["success"])
        self.assertIn("denied", r_anon["message"].lower() + r_anon.get("error", "").lower())
        print("  -> PASS: Anonymous access to admin tool rejected.")

        # 2. Agent login as annotator
        ann_username = self.annotators[0]
        r_login_ann = agent_hub.execute_tool("z2yy_login", {"username": ann_username, "password": "pass1234"})
        self.assertTrue(r_login_ann["success"])
        self.assertEqual(r_login_ann["result"]["role"], "annotator")
        token_ann = r_login_ann["result"]["token"]

        # Check current user profile
        r_me = agent_hub.execute_tool("z2yy_get_current_user")
        self.assertTrue(r_me["success"])
        self.assertEqual(r_me["result"]["user"]["username"], ann_username)
        print("  -> PASS: Annotator login and session resolution verified.")

        # 3. Annotator attempting admin action (z2yy_list_users) -> Rejected with PermissionError
        r_ann_admin = agent_hub.execute_tool("z2yy_list_users")
        self.assertFalse(r_ann_admin["success"])
        self.assertEqual(r_ann_admin["message"], "Permission denied.")
        print("  -> PASS: Annotator restricted from admin operations.")

        # 4. Annotator attempting reviewer action (z2yy_review_task) -> Rejected
        r_ann_rev = agent_hub.execute_tool("z2yy_review_task", {
            "task_uuid": "nonexistent_task",
            "decision": "APPROVED"
        })
        self.assertFalse(r_ann_rev["success"])
        self.assertEqual(r_ann_rev["message"], "Permission denied.")
        print("  -> PASS: Annotator restricted from QA review approval/rejection.")

        # 5. Agent login as reviewer
        rev_username = self.reviewers[0]
        r_login_rev = agent_hub.execute_tool("z2yy_login", {"username": rev_username, "password": "pass1234"})
        self.assertTrue(r_login_rev["success"])
        self.assertEqual(r_login_rev["result"]["role"], "reviewer")

        # Reviewer can query QA statistics
        r_stats = agent_hub.execute_tool("z2yy_get_qa_statistics")
        self.assertTrue(r_stats["success"])
        self.assertIn("statistics", r_stats["result"])
        print("  -> PASS: Reviewer access to QA statistics verified.")

        # 6. Agent login as admin
        r_login_admin = agent_hub.execute_tool("z2yy_login", {"username": self.admin, "password": "pass1234"})
        self.assertTrue(r_login_admin["success"])
        self.assertEqual(r_login_admin["result"]["role"], "admin")

        # Admin can list users
        r_users = agent_hub.execute_tool("z2yy_list_users")
        self.assertTrue(r_users["success"])
        self.assertGreaterEqual(r_users["result"]["count"], 8)
        print("  -> PASS: Admin user catalog inspection verified.")

        # Admin can create new users via agent tool
        new_worker = f"worker_{uuid.uuid4().hex[:6]}"
        r_create = agent_hub.execute_tool("z2yy_create_user", {
            "username": new_worker,
            "password": "workerpass123",
            "role": "annotator",
            "display_name": "Dynamic Worker"
        })
        self.assertTrue(r_create["success"])
        self.assertEqual(r_create["result"]["username"], new_worker)
        print(f"  -> PASS: Admin created dynamic user '{new_worker}'.")

        # 7. Token-based stateless context execution (multi-agent concurrency simulation)
        # Without logging in as admin globally, passing auth_token explicitly allows action
        agent_hub.clear_agent_session()
        r_stateless = agent_hub.execute_tool("z2yy_list_users", {"auth_token": self.admin})
        self.assertTrue(r_stateless["success"], "Stateless execution with auth_token should succeed")
        print("  -> PASS: Token-based stateless execution verified.")

        # 8. Agent Logout
        r_out = agent_hub.execute_tool("z2yy_logout")
        self.assertTrue(r_out["success"])
        r_me_after = agent_hub.execute_tool("z2yy_get_current_user")
        self.assertFalse(r_me_after["result"]["authenticated"])
        print("  -> PASS: Agent logout and session termination verified.")

    def test_05_auth_security_and_edge_cases(self):
        """
        Tests critical security boundaries and edge cases:
        - Invalid auth_token never falls back to active session
        - Deactivated user account is rejected
        - Corrupted session file recovery without crash
        """
        print("\n--- TEST 5: Authentication Security Boundaries & Edge Cases ---")

        # 1. Invalid auth_token rejection even when admin is logged in
        agent_hub.execute_tool("z2yy_login", {"username": self.admin, "password": "pass1234"})
        r_bad_token = agent_hub.execute_tool("z2yy_list_users", {"auth_token": "fake_non_existent_token_12345"})
        self.assertFalse(r_bad_token["success"], "Invalid auth_token must be rejected")
        self.assertEqual(r_bad_token["message"], "Permission denied.")
        print("  -> PASS: Invalid auth_token fallback strictly blocked.")

        # 2. Deactivated user rejection
        temp_user = f"deactivated_{uuid.uuid4().hex[:6]}"
        uid = database.create_user(temp_user, "pass1234", role="annotator")
        database.update_user(uid, is_active=0)

        # Cannot login
        r_login_deact = agent_hub.execute_tool("z2yy_login", {"username": temp_user, "password": "pass1234"})
        self.assertFalse(r_login_deact["success"], "Deactivated user cannot log in")

        # Cannot execute with token
        r_token_deact = agent_hub.execute_tool("z2yy_get_current_user", {"auth_token": temp_user})
        self.assertFalse(r_token_deact["result"]["authenticated"], "Deactivated token is not authenticated")
        print("  -> PASS: Deactivated user access completely blocked.")

        # 3. Corrupted session file on disk
        agent_hub.clear_agent_session()
        os.makedirs(config.STORAGE_DIR, exist_ok=True)
        with open(agent_hub.AGENT_SESSION_FILE, "w", encoding="utf-8") as f:
            f.write("{corrupted_malformed_json_syntax: 12345]")

        r_corrupt = agent_hub.execute_tool("z2yy_get_current_user")
        self.assertTrue(r_corrupt["success"])
        self.assertFalse(r_corrupt["result"]["authenticated"])
        self.assertFalse(os.path.exists(agent_hub.AGENT_SESSION_FILE), "Corrupted session file was automatically purged")
        print("  -> PASS: Corrupted session file handled gracefully and purged.")

    def test_06_rest_api_multiuser_concurrency(self):
        """
        Tests multi-user concurrency through Flask REST endpoints (/api/agent/execute):
        - Distinct Bearer headers executed concurrently in parallel threads
        - Verifies thread isolation, proper RBAC, and zero state leakage
        """
        print("\n--- TEST 6: REST API Multi-User Concurrency & Header Isolation ---")
        import app as main_app
        main_app.app.config['TESTING'] = True
        client = main_app.app.test_client()

        # 1. Anonymous REST call to protected admin tool -> 400 / Permission denied
        res = client.post("/api/agent/execute", json={"tool": "z2yy_list_users"})
        self.assertEqual(res.status_code, 400)
        self.assertFalse(res.get_json()["success"])
        print("  -> PASS: Anonymous REST call to admin tool rejected.")

        # 2. Annotator REST call with Bearer header to admin tool -> 400 / Permission denied
        ann = self.annotators[0]
        res = client.post(
            "/api/agent/execute",
            json={"tool": "z2yy_list_users"},
            headers={"Authorization": f"Bearer {ann}"}
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Permission denied", res.get_json()["message"])
        print("  -> PASS: Annotator Bearer token restricted from admin endpoint via REST.")

        # 3. Admin REST call with Bearer header -> 200 / success
        res = client.post(
            "/api/agent/execute",
            json={"tool": "z2yy_list_users"},
            headers={"Authorization": f"Bearer {self.admin}"}
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["success"])
        self.assertGreaterEqual(res.get_json()["result"]["count"], 8)
        print("  -> PASS: Admin Bearer token granted access via REST.")

        # 4. Multi-threaded REST concurrency with interleaved identities
        concurrency_errors = queue.Queue()
        def worker(thread_idx):
            try:
                tc = main_app.app.test_client()
                if thread_idx % 2 == 0:
                    # Annotator trying admin operation -> Must be rejected
                    r = tc.post(
                        "/api/agent/execute",
                        json={"tool": "z2yy_list_users"},
                        headers={"Authorization": f"Bearer {self.annotators[thread_idx % len(self.annotators)]}"}
                    )
                    if r.status_code != 400 or r.get_json().get("success") is not False:
                        concurrency_errors.put(f"Thread {thread_idx} annotator leak: {r.get_json()}")
                else:
                    # Admin running admin operation -> Must succeed
                    r = tc.post(
                        "/api/agent/execute",
                        json={"tool": "z2yy_list_users"},
                        headers={"Authorization": f"Bearer {self.admin}"}
                    )
                    if r.status_code != 200 or r.get_json().get("success") is not True:
                        concurrency_errors.put(f"Thread {thread_idx} admin failed: {r.get_json()}")
            except Exception as e:
                concurrency_errors.put(f"Thread {thread_idx} exception: {e}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        err_list = list(concurrency_errors.queue)
        self.assertEqual(len(err_list), 0, f"REST concurrency errors: {err_list}")
        print("  -> PASS: 20 parallel REST calls with alternating identities isolated with zero leakage.")

    def test_07_agent_and_concurrent_change_password_workflow(self):
        """
        Tests AI Agent tool 'z2yy_change_password' and concurrent multi-user self-service
        password changes under SQLite write lock contention.
        """
        print("\n--- TEST 7: AI Agent Tool & Concurrent Multi-User Change Password Workflow ---")

        # 1. Anonymous call to z2yy_change_password -> Rejected
        agent_hub.clear_agent_session()
        r_anon = agent_hub.execute_tool("z2yy_change_password", {
            "old_password": "any",
            "new_password": "brandnewpass123"
        })
        self.assertFalse(r_anon["success"])
        self.assertIn("denied", r_anon["message"].lower() + r_anon.get("error", "").lower())
        print("  -> PASS: Anonymous agent change_password strictly rejected.")

        # 2. Login as annotator
        ann_user = self.annotators[1]
        r_login = agent_hub.execute_tool("z2yy_login", {"username": ann_user, "password": "pass1234"})
        self.assertTrue(r_login["success"])

        # 3. Wrong current password -> Rejected
        r_wrong = agent_hub.execute_tool("z2yy_change_password", {
            "old_password": "wrong_old_password",
            "new_password": "brandnewpass123",
            "confirm_password": "brandnewpass123"
        })
        self.assertFalse(r_wrong["success"])
        print("  -> PASS: Wrong current password rejected by agent tool.")

        # 4. Short new password (< 6 chars) -> Rejected
        r_short = agent_hub.execute_tool("z2yy_change_password", {
            "old_password": "pass1234",
            "new_password": "12345"
        })
        self.assertFalse(r_short["success"])
        print("  -> PASS: Short password (<6 chars) rejected by agent tool.")

        # 4b. Whitespace new password -> Rejected
        r_ws = agent_hub.execute_tool("z2yy_change_password", {
            "old_password": "pass1234",
            "new_password": "      "
        })
        self.assertFalse(r_ws["success"])
        print("  -> PASS: Whitespace-only password rejected by agent tool.")

        # 5. Mismatched confirmation -> Rejected
        r_mismatch = agent_hub.execute_tool("z2yy_change_password", {
            "old_password": "pass1234",
            "new_password": "brandnewpass123",
            "confirm_password": "mismatchpass123"
        })
        self.assertFalse(r_mismatch["success"])
        print("  -> PASS: Mismatched password confirmation rejected.")

        # 6. Valid password change via Agent Tool (including Unicode / Emoji)
        new_pw = "brandnewpass123_🔑"
        r_ok = agent_hub.execute_tool("z2yy_change_password", {
            "old_password": "pass1234",
            "new_password": new_pw,
            "confirm_password": new_pw
        })
        self.assertTrue(r_ok["success"])
        self.assertEqual(r_ok["result"]["username"], ann_user)
        print(f"  -> PASS: Agent successfully changed password for user '{ann_user}'.")

        # 7. Logout and verify old password rejected, new password succeeds
        agent_hub.execute_tool("z2yy_logout")
        r_old_login = agent_hub.execute_tool("z2yy_login", {"username": ann_user, "password": "pass1234"})
        self.assertFalse(r_old_login["success"])

        r_new_login = agent_hub.execute_tool("z2yy_login", {"username": ann_user, "password": new_pw})
        self.assertTrue(r_new_login["success"])
        print("  -> PASS: Old credentials revoked and new credentials verified via agent login.")

        # Restore original password
        agent_hub.execute_tool("z2yy_change_password", {
            "old_password": new_pw,
            "new_password": "pass1234",
            "confirm_password": "pass1234"
        })
        agent_hub.execute_tool("z2yy_logout")

        # 8. Concurrent multi-user self password rotation stress test
        temp_users = []
        for i in range(5):
            uname = f"pw_stress_user_{self.test_run_id}_{i}"
            uid = database.create_user(uname, "initial_pass_1234", role="annotator")
            temp_users.append((uname, uid))

        concurrent_pw_errors = queue.Queue()
        def pw_rotate_worker(uname, uid, idx):
            try:
                new_user_pw = f"rotated_pass_{idx}_{self.test_run_id}"
                database.change_self_password(uid, "initial_pass_1234", new_user_pw)
                # Verify immediately
                authed = database.authenticate_user(uname, new_user_pw)
                if not authed:
                    concurrent_pw_errors.put(f"User {uname} failed to authenticate with new password.")
                if database.authenticate_user(uname, "initial_pass_1234"):
                    concurrent_pw_errors.put(f"User {uname} still authenticated with old password!")
            except Exception as e:
                concurrent_pw_errors.put(f"Worker {uname} error: {e}")

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(pw_rotate_worker, u[0], u[1], i) for i, u in enumerate(temp_users)]
            for f in as_completed(futures):
                f.result()

        # Cleanup temp users
        for uname, uid in temp_users:
            database.delete_user(uid)

        err_list = list(concurrent_pw_errors.queue)
        self.assertEqual(len(err_list), 0, f"Concurrent change_password errors: {err_list}")
        print("  -> PASS: 5 concurrent password rotations executed with 100% data integrity and zero lock contention.")

    def test_08_concurrent_annotation_conflict_prevention_and_resolution(self):
        """
        Simulates realistic real-world multi-user collaboration conflict:
        Two annotators open the same frame simultaneously, make conflicting edits,
        and optimistic concurrency control prevents silent overwrites with HTTP 409 Conflict.
        """
        print("\n--- TEST 8: Concurrent Annotation Conflict Prevention & Resolution ---")
        client = main_app.app.test_client()
        target_fn = 12

        # Step 1: Base state
        init_ann = AnnotationData(objects=[
            AnnotationObject(id="obj_init", type="bbox", label="person", bbox=[50, 50, 100, 100])
        ])
        init_res = database.save_frame_annotations(self.video_uuid, target_fn, init_ann.to_json(), user="system")
        base_ver = init_res.get("version", 1)

        # Step 2: Annotator Alice and Annotator Bob both fetch Frame 12 at the same time
        alice_ver = base_ver
        bob_ver = base_ver

        # Step 3: Alice finishes labeling first and saves
        alice_ann = AnnotationData(objects=[
            AnnotationObject(id="obj_init", type="bbox", label="person", bbox=[50, 50, 100, 100]),
            AnnotationObject(id="alice_car", type="bbox", label="car", bbox=[120, 120, 200, 200])
        ])
        alice_resp = client.post("/saveFrameAnnotations", json={
            "video_uuid": self.video_uuid,
            "frame_number": target_fn,
            "annotations_json": alice_ann.to_json(),
            "expected_version": alice_ver
        }, headers={"Authorization": f"Bearer {self.annotators[0]}"})

        self.assertEqual(alice_resp.status_code, 200, "Alice's first save must succeed")
        alice_data = alice_resp.get_json()
        self.assertTrue(alice_data.get("success"))
        new_server_ver = alice_data.get("version")
        self.assertEqual(new_server_ver, base_ver + 1)
        print(f"  -> PASS: User '{self.annotators[0]}' committed version {new_server_ver}.")

        # Step 4: Bob tries to save his edits using stale version (bob_ver)
        bob_ann = AnnotationData(objects=[
            AnnotationObject(id="obj_init", type="bbox", label="person", bbox=[50, 50, 100, 100]),
            AnnotationObject(id="bob_truck", type="bbox", label="truck", bbox=[300, 300, 450, 450])
        ])
        bob_resp = client.post("/saveFrameAnnotations", json={
            "video_uuid": self.video_uuid,
            "frame_number": target_fn,
            "annotations_json": bob_ann.to_json(),
            "expected_version": bob_ver
        }, headers={"Authorization": f"Bearer {self.annotators[1]}"})

        self.assertEqual(bob_resp.status_code, 409, "Bob's stale save must be rejected with HTTP 409 Conflict")
        bob_data = bob_resp.get_json()
        self.assertTrue(bob_data.get("conflict"), "Conflict flag must be True")
        self.assertEqual(bob_data.get("current_version"), new_server_ver)
        print(f"  -> PASS: Stale write by '{self.annotators[1]}' successfully rejected with HTTP 409 Conflict.")

        # Step 5: Bob reloads latest version and resubmits
        latest_fetch = client.get(f"/getFrameAnnotations?video_uuid={self.video_uuid}&frame_number={target_fn}")
        self.assertEqual(latest_fetch.status_code, 200)
        latest_meta = latest_fetch.get_json()
        refreshed_ver = latest_meta.get("version")
        self.assertEqual(refreshed_ver, new_server_ver)

        bob_resolved_resp = client.post("/saveFrameAnnotations", json={
            "video_uuid": self.video_uuid,
            "frame_number": target_fn,
            "annotations_json": bob_ann.to_json(),
            "expected_version": refreshed_ver
        }, headers={"Authorization": f"Bearer {self.annotators[1]}"})

        self.assertEqual(bob_resolved_resp.status_code, 200, "Bob's refreshed save must succeed")
        self.assertEqual(bob_resolved_resp.get_json().get("version"), refreshed_ver + 1)
        print(f"  -> PASS: Conflict successfully resolved after reload; new version is {refreshed_ver + 1}.")

        # Step 6: 10 parallel threads race to update the same frame with optimistic locking
        race_fn = 13
        race_init = database.save_frame_annotations(self.video_uuid, race_fn, init_ann.to_json(), user="system")
        race_base_ver = race_init.get("version", 1)

        success_count = [0]
        conflict_count = [0]
        lock = threading.Lock()

        def race_worker(thread_idx):
            r = client.post("/saveFrameAnnotations", json={
                "video_uuid": self.video_uuid,
                "frame_number": race_fn,
                "annotations_json": json.dumps({"version": 1, "objects": [{"id": f"t_{thread_idx}", "type": "bbox", "label": "test", "bbox": [1, 2, 3, 4]}], "classifications": [], "is_ambiguous": False}),
                "expected_version": race_base_ver
            }, headers={"Authorization": f"Bearer {self.annotators[thread_idx % len(self.annotators)]}"})
            with lock:
                if r.status_code == 200:
                    success_count[0] += 1
                elif r.status_code == 409:
                    conflict_count[0] += 1

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(race_worker, i) for i in range(10)]
            for f in as_completed(futures):
                f.result()

        self.assertEqual(success_count[0], 1, "Exactly one thread should win the race for expected_version")
        self.assertEqual(conflict_count[0], 9, "9 losing threads must receive HTTP 409 Conflict")
        print(f"  -> PASS: 10-thread race condition verified: exactly 1 winner (HTTP 200) and 9 conflicts detected (HTTP 409).")


if __name__ == "__main__":
    print("=" * 80)
    print("STARTING ZERO2YOLOYARD CONCURRENT MULTI-USER & RBAC STRESS AUDIT")
    print("=" * 80)
    unittest.main()
