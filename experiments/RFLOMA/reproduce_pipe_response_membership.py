"""Forward the legacy template build command to the offline implementation."""

from .offline.reproduce_pipe_response_membership import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
