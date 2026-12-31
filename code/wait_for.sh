#!/bin/bash
# Wait until a results file exists. Usage: wait_for.sh <file>
until [ -f "$1" ]; do sleep 20; done; echo "ready: $1"
