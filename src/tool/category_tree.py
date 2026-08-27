import os
import pickle

from datasets import load_dataset
from tqdm import tqdm


class CategoryTree:
    """
    Hierarchical taxonomy in Amazon Reviews '23.

    Root: domain name
    Paths are built from item['categories'].
    Since all item['categories'] start with the domain name,
    the first category is skipped when creating branches.
    """

    def __init__(self, name, path=None):
        self.name = name
        self.path = [name] if path is None else path + [name]
        self.children = {}
        self.item_count = 0
        self.item_ids = []

    def add_path(self, path, item_id=None):
        if not path:
            self.item_count += 1
            self.item_ids.append(item_id)
            return
        head, *tail = path
        if head not in self.children:
            self.children[head] = CategoryTree(head, self.path)
        self.item_count += 1
        self.item_ids.append(item_id)
        self.children[head].add_path(tail, item_id)

    def to_dict(self):
        return {
            self.name: {
                "count": self.item_count,
                "items": self.item_ids,
                "path": self.path,
                "children": {
                    child: node.to_dict()[node.name]
                    for child, node in self.children.items()
                },
            }
        }

    def get_count(self, key):
        if self.name == key:
            return self.item_count
        for child in self.children.values():
            result = child.get_count(key)
            if result is not None:
                return result
        return None

    def get_all_subcategories(self, path):
        """
        Given a category path,
        return a list of all descendant subcategory names under the target node.
        Domain name and first catogory in catogory path are the same. Skip here
        """
        if not path or len(path) == 0:
            return []

        node = self
        for part in path:
            if part in node.children:
                node = node.children[part]
            elif path[0] == node.name:
                continue
            else:
                return []
        return self._collect_subcategory_names(node) + [node.name]

    def _collect_subcategory_names(self, node):
        names = []
        for child_name, child_node in node.children.items():
            names.append(child_name)
            names.extend(self._collect_subcategory_names(child_node))
        return names

    @staticmethod
    def from_dict(data):
        ((name, content),) = data.items()
        node = CategoryTree(name, content.get("path", [name])[:-1])
        node.item_count = content["count"]
        node.items = content.get("items", [])
        for child_name, child_dict in content["children"].items():
            node.children[child_name] = CategoryTree.from_dict({child_name: child_dict})
        return node


class AmazonCategoryTree:
    def __init__(self, domain="Electronics"):
        self.domain = domain
        self.filename = f"trees/{domain}_category_tree.pkl"

        if not os.path.exists("trees"):
            os.makedirs("trees")
        self.tree = None
        self.items = []
        self.parent_asin_to_item_ids = {}
        self.load()

    def load(self):
        if os.path.exists(self.filename):
            try:
                with open(self.filename, "rb") as f:
                    loaded_obj = pickle.load(f)
                    self.__dict__.update(loaded_obj.__dict__)
                print(f"Loaded amazon category tree from {self.filename}")
                return
            except Exception as e:
                print(f"Failed to load from {self.filename}: {e}")
        print("Falling back to loading from HuggingFace dataset...")
        self.load_from_hf()

    def load_from_hf(self):
        dataset = load_dataset(
            "McAuley-Lab/Amazon-Reviews-2023",
            f"raw_meta_{self.domain}",
            split="full",
            trust_remote_code=True,
        )

        filtered_dataset = dataset.filter(
            lambda x: (
                x["price"] != "None"
                and x["title"] != "None"
                # CSales also filters out items with empty features
                # and len(x["features"])
                and len(x["description"])
                and len(x["categories"])
            ),
            num_proc=8,
        )
        self.tree = CategoryTree(self.domain)

        for i, obj in enumerate(tqdm(filtered_dataset)):
            obj["id"] = i
            self.parent_asin_to_item_ids.setdefault(obj["parent_asin"], []).append(i)
            self.items.append(obj)
            # Domain name and first catogory in catogory path are the same.
            # Skip saving twice
            self.tree.add_path(obj["categories"][1:], item_id=obj["id"])
        self.save()

    def save(self):
        with open(self.filename, "wb") as f:
            pickle.dump(self, f)

    def get_count(self, key):
        if self.tree is None:
            raise ValueError("Tree not loaded yet. Call load() first.")
        return self.tree.get_count(key)

    def get_item_by_ids(self, item_ids: list[int]) -> list[dict[str, any]]:
        return [
            self.items[item_id] for item_id in item_ids if item_id < len(self.items)
        ]

    def get_all_subcategories(self, category_path: list[str]) -> list[str]:
        """
        Given a category path (list of category names),
        return all descendant subcategory names under that node.
        """
        if self.tree is None:
            raise ValueError("Tree not loaded yet. Call load() first.")
        return self.tree.get_all_subcategories(category_path)

    def get_all_item_count_under_path(self, category_path: list[str]) -> int:
        """
        Given a category path (list of category names),
        return all item count under that node.
        """
        if self.tree is None:
            raise ValueError("Tree not loaded yet. Call load() first.")
        if not category_path or len(category_path) == 0:
            return 0

        node = self.tree
        for part in category_path:
            if part in node.children:
                node = node.children[part]
            elif category_path[0] == node.name:
                continue
            else:
                return 0
        return node.item_count

    def get_item_ids_by_category_path(self, category_path: list[str]) -> list[int]:
        """Get all item ids under the given category path."""
        if not category_path:
            return []
        node = self.tree
        for part in category_path[1:]:
            if part in node.children:
                node = node.children[part]
                print(node.item_count)
            else:
                return []
        print(node.name)
        return node.item_ids

    def get_childrens(self, category_path: list[str]) -> list[str]:
        """Only return direct children of the given category path."""
        if self.tree is None:
            raise ValueError("Tree not loaded yet. Call load() first.")
        node = self.tree
        for part in category_path[1:]:
            if part in node.children:
                node = node.children[part]
            else:
                return []
        return list(node.children.keys())

    def _find_node(self, node, key):
        if node.name == key:
            return node
        for child in node.children.values():
            result = self._find_node(child, key)
            if result is not None:
                return result
        return None


if __name__ == "__main__":
    tree = AmazonCategoryTree("Electronics")
