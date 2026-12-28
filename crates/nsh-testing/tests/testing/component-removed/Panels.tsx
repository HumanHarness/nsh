import { type Element, mount, signal, Text, View, type ViewRef } from "nsh";
import { Window } from "nsh/desktop";
import { ResizablePanel, ResizablePanelGroup } from "nsh/base";

// A panel the app takes away and puts back, holding its `ref` and its
// element: away, its group gives it no room, no handle and no size.
const refs: ViewRef[] = [];
const shown = signal(true);
const sizes = signal("none");
let kept: Element | undefined;

const panel = (name: string) => (
  <ResizablePanel ref={(node) => refs.push(node)}>
    <Text>{`panel ${name}`}</Text>
  </ResizablePanel>
);

function App() {
  return (
    <View style={{ width: 602, height: 300 }}>
      <View testID="toggle" onPress={() => shown.set(!shown())} style={{ height: 40 }}>
        <Text>{`Sizes: ${sizes()}`}</Text>
      </View>
      <ResizablePanelGroup handleAccessibilityLabel="Resize" onResize={(e) => sizes.set(e.sizes.map((size) => Math.round(size)).join(" "))}>
        {panel("first")}
        {shown() ? (kept ??= panel("kept")) : null}
        {panel("last")}
      </ResizablePanelGroup>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
