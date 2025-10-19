from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Iterable


class EndIndex:
    """A mutable end index holder used by all leaves.

    In Ukkonen's algorithm, all leaves share the same end index which is
    incremented at each phase. Internal nodes use an immutable EndIndex
    that is not shared.
    """

    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value = value

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"EndIndex({self.value})"


class Node:
    """A node in the suffix tree.

    Each node represents an edge from its parent labelled by text[start:end].
    The root node is a special node with start = -1.
    """

    __slots__ = ("start", "end", "children", "suffix_link")

    def __init__(self, start: int, end: EndIndex) -> None:
        self.start: int = start
        self.end: EndIndex = end
        self.children: Dict[str, Node] = {}
        self.suffix_link: Optional[Node] = None

    def edge_length(self, current_index: int) -> int:
        # Root has a virtual edge length of 0
        if self.start == -1:
            return 0
        return self.end.value - self.start + 1

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"Node(start={self.start}, end={self.end.value}, "
            f"children={list(self.children.keys())}, "
            f"suffix_link_start={getattr(self.suffix_link, 'start', None)})"
        )


class SuffixTree:
    """Ukkonen's online suffix tree for a single string.

    This implementation appends a unique terminal character that does not
    occur in the input text, which guarantees that every suffix ends at a
    leaf and that no suffix is a prefix of another.

    Public operations:
    - contains(pattern): substring membership in O(len(pattern))
    - leaf_count(): number of leaves (equals len(text) with terminal)
    """

    def __init__(self, text: str, append_terminal: bool = True, terminal: str = "$") -> None:
        if append_terminal:
            if terminal in text:
                terminal = self._choose_unique_terminal(text)
            text = text + terminal
        else:
            # Strongly recommended to use a terminal; without it, correctness
            # for some corner cases is harder to guarantee.
            if len(text) == 0:
                # Allow empty text even without a terminal
                pass
        self.text: str = text

        # Global end shared by all leaves; will be incremented every phase
        self._leaf_end = EndIndex(-1)

        # Active point and global state
        self._root = Node(start=-1, end=EndIndex(-1))
        self._root.suffix_link = self._root
        self._active_node: Node = self._root
        self._active_edge: int = -1  # index in text
        self._active_length: int = 0
        self._remainder: int = 0

        # Build the tree online
        for index in range(len(self.text)):
            self._extend(index)

    # ------------------------
    # Construction (Ukkonen)
    # ------------------------
    def _choose_unique_terminal(self, text: str) -> str:
        # Pick the first non-occurring control/ASCII char
        for codepoint in range(1, 256):  # avoid NUL; keep portable
            candidate = chr(codepoint)
            if candidate not in text:
                return candidate
        raise ValueError("Unable to find a unique terminal character")

    def _walk_down(self, next_node: Node) -> bool:
        edge_len = next_node.edge_length(self._leaf_end.value)
        if self._active_length >= edge_len:
            self._active_edge += edge_len
            self._active_length -= edge_len
            self._active_node = next_node
            return True
        return False

    def _extend(self, phase_index: int) -> None:
        self._leaf_end.value = phase_index
        self._remainder += 1
        last_created_internal: Optional[Node] = None

        while self._remainder > 0:
            if self._active_length == 0:
                self._active_edge = phase_index

            edge_char = self.text[self._active_edge]

            if edge_char not in self._active_node.children:
                # Rule 2 (new leaf)
                leaf = Node(start=phase_index, end=self._leaf_end)
                self._active_node.children[edge_char] = leaf

                if last_created_internal is not None and self._active_node is not self._root:
                    last_created_internal.suffix_link = self._active_node
                    last_created_internal = None
            else:
                next_node = self._active_node.children[edge_char]

                if self._walk_down(next_node):
                    # Start next iteration from the deeper active point
                    continue

                # Check the next character on the edge
                next_char_index = next_node.start + self._active_length
                if self.text[next_char_index] == self.text[phase_index]:
                    # Rule 3 (showstopper)
                    if last_created_internal is not None and self._active_node is not self._root:
                        last_created_internal.suffix_link = self._active_node
                        last_created_internal = None

                    self._active_length += 1
                    # Important: stop this phase here
                    break

                # Need to split the edge and create an internal node
                split_end = EndIndex(next_node.start + self._active_length - 1)
                split = Node(start=next_node.start, end=split_end)
                self._active_node.children[edge_char] = split

                # Adjust the existing child
                next_node.start = next_node.start + self._active_length
                split.children[self.text[next_node.start]] = next_node

                # Create a new leaf from the split
                leaf = Node(start=phase_index, end=self._leaf_end)
                split.children[self.text[phase_index]] = leaf

                # Suffix link management
                if last_created_internal is not None:
                    last_created_internal.suffix_link = split
                last_created_internal = split

            self._remainder -= 1

            if self._active_node is self._root and self._active_length > 0:
                self._active_length -= 1
                self._active_edge = phase_index - self._remainder + 1
            elif self._active_node is not self._root:
                self._active_node = self._active_node.suffix_link or self._root

    # ------------------------
    # Public queries
    # ------------------------
    def contains(self, pattern: str) -> bool:
        """Return True if pattern occurs as a substring of the text.

        The pattern must not contain the terminal character if one was appended.
        """
        if not pattern:
            return True
        # Disallow searching for a pattern that includes the terminal; such a
        # pattern can only match the final leaf and is rarely intended.
        last_char = self.text[-1]
        if pattern and last_char in pattern:
            return False

        node = self._root
        i = 0
        while i < len(pattern):
            ch = pattern[i]
            child = node.children.get(ch)
            if child is None:
                return False

            # Traverse as far as possible on this edge
            edge_start = child.start
            edge_end = child.end.value
            j = edge_start
            while j <= edge_end and i < len(pattern):
                if self.text[j] != pattern[i]:
                    return False
                j += 1
                i += 1

            if i == len(pattern):
                return True

            # Move to the next node down
            node = child
        return True

    def leaf_count(self) -> int:
        """Return the number of leaves in the suffix tree."""
        def dfs(n: Node) -> int:
            if not n.children:
                return 1
            total = 0
            for child in n.children.values():
                total += dfs(child)
            return total

        return dfs(self._root)

    # Convenience methods for testing and exploration
    def edges(self) -> Iterable[str]:  # pragma: no cover - not used in tests
        """Yield all edge labels as strings."""
        def walk(node: Node):
            for child in node.children.values():
                yield self.text[child.start : child.end.value + 1]
                yield from walk(child)

        yield from walk(self._root)
