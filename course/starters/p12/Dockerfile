# Write the Dockerfile for the assistant. Build it from the repository's top folder:
#   docker build -f projects/p12/Dockerfile -t ask-the-course .
# so that it can copy both course/lessons and projects/p12/assistant.
# 1. Start FROM a small official Python 3.12 image, and install requirements.txt.
# 2. Copy the lessons and set LESSONS_DIR to where they are; set DATABASE_URL to a file in a
#    folder that your non-root user can write to.
# 3. Copy the assistant package, create a user that isn't root and switch to it.
# 4. EXPOSE 8000 and start uvicorn with --factory, on 0.0.0.0 port 8000.
