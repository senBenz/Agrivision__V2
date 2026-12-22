/** Crops the model knows both healthy and diseased. A backend test compares this list with the model's classes. */
export const CROPS = ["apple", "bell pepper", "cherry", "corn", "grape", "peach", "potato", "strawberry", "tomato"];

export const CROP_LIST = `${CROPS.slice(0, -1).join(", ")} and ${CROPS.at(-1)}`;
