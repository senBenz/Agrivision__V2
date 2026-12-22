import pytest
from sqlalchemy.exc import IntegrityError

from backend.db import Photo


def photo(analysis, position, **fields):
    return Photo(analysis_id=analysis.id, position=position, filename="leaf.jpg", sha256="a" * 64, **fields)


def test_same_photo_once_per_analysis(session, analysis):
    session.add(photo(analysis, 1))
    session.commit()
    session.add(photo(analysis, 2))
    with pytest.raises(IntegrityError):
        session.commit()


def test_refused_copies_can_be_listed(session, analysis):
    session.add_all([photo(analysis, 1), photo(analysis, 2, refused_reason="Already added."),
                     photo(analysis, 3, refused_reason="Already added.")])
    session.commit()


def test_new_analysis_is_uploading(session, analysis):
    session.refresh(analysis)
    assert analysis.state == "uploading"
    assert analysis.created_at.tzinfo is not None
