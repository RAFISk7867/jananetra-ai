"""Authentication, user profile, session management, and settings endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import User, UserActivity, UserSession
from backend.schemas import (
    AuthTokenResponse,
    ForgotPasswordRequest,
    LoginRequest,
    PasswordChangeRequest,
    RegisterRequest,
    SessionInfo,
    UserResponse,
    UserSettingsUpdate,
)
from backend.security import (
    create_access_token,
    get_current_user,
    get_current_user_and_session,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _log_activity(db: Session, user_id: str, action_type: str, summary: str, entity_type: str | None = None, entity_id: str | None = None) -> None:
    db.add(
        UserActivity(
            user_id=user_id,
            action_type=action_type,
            entity_type=entity_type,
            entity_id=entity_id,
            summary=summary,
        )
    )


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)) -> AuthTokenResponse:
    email_norm = payload.email.strip().lower()
    existing = db.query(User).filter(User.email == email_norm).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    user = User(
        email=email_norm,
        full_name=payload.full_name.strip(),
        organization=payload.organization.strip() if payload.organization else None,
        role=payload.role,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.flush()

    token, jti, expires_at = create_access_token(user.id, user.email)
    session = UserSession(
        user_id=user.id,
        token_jti=jti,
        user_agent=request.headers.get("user-agent", "")[:255] or None,
        ip_address=request.client.host if request.client else None,
        expires_at=expires_at,
    )
    db.add(session)
    _log_activity(db, user.id, "register", f"Registered Jananetra AI account ({user.role}).", "user", user.id)
    db.commit()
    db.refresh(user)

    return AuthTokenResponse(
        access_token=token,
        expires_at=expires_at,
        user=UserResponse.model_validate(user),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)) -> AuthTokenResponse:
    email_norm = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email_norm).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated.",
        )

    token, jti, expires_at = create_access_token(user.id, user.email)
    session = UserSession(
        user_id=user.id,
        token_jti=jti,
        user_agent=request.headers.get("user-agent", "")[:255] or None,
        ip_address=request.client.host if request.client else None,
        expires_at=expires_at,
    )
    db.add(session)
    _log_activity(db, user.id, "login", "Signed in to Jananetra AI workspace.", "session", session.id)
    db.commit()

    return AuthTokenResponse(
        access_token=token,
        expires_at=expires_at,
        user=UserResponse.model_validate(user),
    )


@router.post("/logout")
def logout(
    pair: tuple[User, UserSession] = Depends(get_current_user_and_session),
    db: Session = Depends(get_db),
) -> dict:
    user, session = pair
    session.is_revoked = True
    _log_activity(db, user.id, "logout", "Signed out and revoked active session.", "session", session.id)
    db.commit()
    return {"message": "Signed out successfully."}


@router.get("/me", response_model=UserResponse)
def get_me(user: User = Depends(get_current_user)) -> UserResponse:
    return UserResponse.model_validate(user)


@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest, db: Session = Depends(get_db)) -> dict:
    # Always return a uniform response to prevent user enumeration
    _ = db.query(User.id).filter(User.email == payload.email.strip().lower()).first()
    return {
        "message": (
            "If an account exists for that email address, password recovery instructions "
            "have been queued by your administrator or configured mail service."
        )
    }


@router.patch("/settings", response_model=UserResponse)
def update_settings(
    payload: UserSettingsUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()
    if payload.organization is not None:
        user.organization = payload.organization.strip() or None
    if payload.theme_preference is not None:
        user.theme_preference = payload.theme_preference
    if payload.default_model is not None:
        user.default_model = payload.default_model
    if payload.default_confidence is not None:
        user.default_confidence = payload.default_confidence
    user.updated_at = datetime.now(timezone.utc)
    _log_activity(db, user.id, "settings_update", "Updated user profile and workspace preferences.", "user", user.id)
    db.commit()
    db.refresh(user)
    return UserResponse.model_validate(user)


@router.post("/change-password")
def change_password(
    payload: PasswordChangeRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )
    user.password_hash = hash_password(payload.new_password)
    user.updated_at = datetime.now(timezone.utc)
    _log_activity(db, user.id, "password_change", "Updated account password.", "user", user.id)
    db.commit()
    return {"message": "Password updated successfully."}


@router.get("/sessions", response_model=list[SessionInfo])
def list_sessions(
    pair: tuple[User, UserSession] = Depends(get_current_user_and_session),
    db: Session = Depends(get_db),
) -> list[SessionInfo]:
    user, current_session = pair
    sessions = (
        db.query(UserSession)
        .filter(UserSession.user_id == user.id)
        .order_by(UserSession.created_at.desc())
        .limit(20)
        .all()
    )
    return [
        SessionInfo(
            id=s.id,
            user_agent=s.user_agent,
            ip_address=s.ip_address,
            is_revoked=s.is_revoked,
            expires_at=s.expires_at,
            created_at=s.created_at,
            is_current=(s.id == current_session.id),
        )
        for s in sessions
    ]


@router.delete("/sessions/{session_id}")
def revoke_session(
    session_id: str,
    pair: tuple[User, UserSession] = Depends(get_current_user_and_session),
    db: Session = Depends(get_db),
) -> dict:
    user, _ = pair
    target = (
        db.query(UserSession)
        .filter(UserSession.id == session_id, UserSession.user_id == user.id)
        .first()
    )
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    target.is_revoked = True
    db.commit()
    return {"message": "Session revoked."}
