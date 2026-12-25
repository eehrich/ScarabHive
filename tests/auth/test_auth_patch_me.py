"""
Test for PATCH /auth/me endpoint
"""

import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI

from agent_system.api.auth_endpoints import router
from agent_system.auth.database import setup_database, get_db
from agent_system.auth.models import UserCreate, UserRole


@pytest.fixture
def temp_db(tmp_path):
    """Create a temporary database for testing."""
    return setup_database(tmp_path / "test_users.db")


@pytest.fixture
def test_user(temp_db):
    """Create a test user in the database."""
    user_data = UserCreate(
        username="testuser",
        email="test@example.com",
        password="password123",
        full_name="Test User",
        role=UserRole.USER,
        is_active=True
    )
    return temp_db.create_user(user_data)


@pytest.fixture
def client(temp_db):
    """Create test client with temporary database."""
    app = FastAPI()
    app.include_router(router)
    
    # Override database dependency
    app.dependency_overrides[get_db] = lambda: temp_db
    
    return TestClient(app)


def test_patch_me_update_email(client, test_user):
    """Test updating user email via PATCH /auth/me"""
    # Login first to get token
    login_response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "password123"}
    )
    assert login_response.status_code == 200
    token = login_response.json()["access_token"]
    
    # Update email
    response = client.patch(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
        json={"email": "newemail@example.com", "current_password": "password123"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["email"] == "newemail@example.com"
    assert data["username"] == "testuser"
    

def test_patch_me_update_full_name(client, test_user):
    """Test updating user full name via PATCH /auth/me"""
    # Login first
    login_response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "password123"}
    )
    token = login_response.json()["access_token"]
    
    # Update full name
    response = client.patch(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
        json={"full_name": "New Full Name"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["full_name"] == "New Full Name"


def test_patch_me_update_password(client, test_user):
    """Test updating password via PATCH /auth/me"""
    # Login with old password
    login_response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "password123"}
    )
    token = login_response.json()["access_token"]
    
    # Update password
    response = client.patch(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
        json={"password": "newpassword123", "current_password": "password123"}
    )

    assert response.status_code == 200
    
    # Login with new password should work
    new_login = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "newpassword123"}
    )
    assert new_login.status_code == 200
    
    # Old password should not work
    old_login = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "password123"}
    )
    assert old_login.status_code == 401


def test_patch_me_unauthorized(client):
    """Test PATCH /auth/me without authentication"""
    response = client.patch(
        "/auth/me",
        json={"email": "hack@example.com"}
    )
    
    assert response.status_code == 401


def test_patch_me_multiple_fields(client, test_user):
    """Test updating multiple fields at once"""
    # Login
    login_response = client.post(
        "/auth/login",
        json={"username": "testuser", "password": "password123"}
    )
    token = login_response.json()["access_token"]
    
    # Update multiple fields
    response = client.patch(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "email": "updated@example.com",
            "full_name": "Updated Name",
            "current_password": "password123",
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["email"] == "updated@example.com"
    assert data["full_name"] == "Updated Name"


def _token(client):
    return client.post("/auth/login", json={
        "username": "testuser", "password": "password123"}).json()["access_token"]


@pytest.mark.parametrize("field, value", [("role", "admin"), ("is_active", False)])
def test_patch_me_cannot_change_role_or_active_state(client, test_user, temp_db, field, value):
    """Any logged-in user could PATCH themselves to admin: the endpoint took
    the admin UserUpdate schema and wrote role straight to the database."""
    response = client.patch("/auth/me", headers={"Authorization": f"Bearer {_token(client)}"},
                            json={field: value})

    assert response.status_code == 422
    stored = temp_db.get_user_by_id(test_user.id)
    assert stored.role == UserRole.USER
    assert stored.is_active is True


def test_patch_me_password_needs_the_current_one(client, test_user):
    headers = {"Authorization": f"Bearer {_token(client)}"}

    missing = client.patch("/auth/me", headers=headers, json={"password": "newpassword123"})
    wrong = client.patch("/auth/me", headers=headers,
                         json={"password": "newpassword123", "current_password": "nope-nope"})

    assert missing.status_code == 400
    assert wrong.status_code == 403
    assert client.post("/auth/login", json={
        "username": "testuser", "password": "password123"}).status_code == 200


def test_patch_me_email_needs_the_current_password(client, test_user, temp_db):
    """The email is where a password reset link goes: a login alone that sets it would own the account."""
    headers = {"Authorization": f"Bearer {_token(client)}"}

    missing = client.patch("/auth/me", headers=headers, json={"email": "thief@example.com"})
    wrong = client.patch("/auth/me", headers=headers,
                         json={"email": "thief@example.com", "current_password": "nope-nope"})

    assert missing.status_code == 400 and "email" in missing.json()["detail"]
    assert wrong.status_code == 403
    assert temp_db.get_user_by_id(test_user.id).email == test_user.email


def test_patch_me_the_same_email_with_a_new_name_needs_no_password(client, test_user):
    """The profile form sends the email it shows with every save."""
    response = client.patch("/auth/me", headers={"Authorization": f"Bearer {_token(client)}"},
                            json={"email": test_user.email, "full_name": "Renamed"})

    assert response.status_code == 200, response.text
    assert response.json()["full_name"] == "Renamed"


def test_patch_me_email_is_refused_when_a_reset_came_between_the_check_and_the_write(client, test_user, temp_db,
                                                                                     monkeypatch):
    """The old password authorised the change; an admin's reset meanwhile shuts it out, as for a new password."""
    from agent_system.api import auth_endpoints
    from agent_system.auth.models import UserUpdate

    real = auth_endpoints.verify_password

    def checked_then_reset(plain, hashed):
        verdict = real(plain, hashed)
        temp_db.update_user(test_user.id, UserUpdate(password="reset-by-admin-1"))
        return verdict
    headers = {"Authorization": f"Bearer {_token(client)}"}
    monkeypatch.setattr(auth_endpoints, "verify_password", checked_then_reset)

    response = client.patch("/auth/me", headers=headers,
                            json={"email": "thief@example.com", "current_password": "password123"})

    assert response.status_code == 409, response.text
    assert temp_db.get_user_by_id(test_user.id).email == test_user.email


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_the_current_password_cannot_be_tried_without_limit(client, test_user, temp_db):
    """Whoever holds the cookie alone must not find out the password here: the sign-in's limit counts these tries."""
    login = client.post("/auth/login", json={"username": "testuser", "password": "password123"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    change = {"email": "thief@example.com"}

    wrong = [client.patch("/auth/me", headers=headers, json={**change, "current_password": f"guess-number-{n}"})
             for n in range(10)]
    held = client.patch("/auth/me", headers=headers, json={**change, "current_password": "password123"})

    assert {answer.status_code for answer in wrong} == {403}
    assert held.status_code == 429 and int(held.headers["Retry-After"]) > 0, held.text
    assert temp_db.get_user_by_username("testuser").email == "test@example.com"
    sign_in = client.post("/auth/login", json={"username": "testuser", "password": "password123"})
    assert sign_in.status_code == 429, "one count: the guesses hold back the sign-in as well"
