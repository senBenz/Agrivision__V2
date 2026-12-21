#!/bin/sh
# Creates the buckets, one MinIO user per agent, and attaches each agent's policy.
# Runs once in the minio-init container (docker-compose.yml).
set -e
mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"
for bucket in raw datasets registry reports; do mc mb --ignore-existing "local/$bucket"; done
for agent in data training qa gate release ui; do
  upper=$(echo "$agent" | tr a-z A-Z)
  eval access="\$AGENTOPS_${upper}_ACCESS_KEY"
  eval secret="\$AGENTOPS_${upper}_SECRET_KEY"
  mc admin user add local "$access" "$secret"
  mc admin policy create local "$agent-agent" "/policies/$agent.json" 2>/dev/null || true
  mc admin policy attach local "$agent-agent" --user "$access" 2>/dev/null || true
  echo "user $access -> policy $agent-agent"
done
